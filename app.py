from pathlib import Path
import json
import io
import os
import base64
import joblib
import pandas as pd
import numpy as np
from flask import Flask, abort, render_template, request, redirect, url_for, flash, send_file
from vercel.headers import set_headers
from sklearn.ensemble import IsolationForest
from feature_engineering import engineer_features, validate_columns, FEATURE_COLUMNS
from anomaly_detection import score_models, explain_record, recommend_action

ROOT = Path(__file__).resolve().parent
IS_VERCEL = os.environ.get('VERCEL') == '1'
app = Flask(__name__, static_folder='public/static', static_url_path='/static')
# Set FLASK_SECRET_KEY in Vercel for a stable production session key.
# The fallback keeps the demo bootable if the environment variable is not set.
app.secret_key = os.environ.get('FLASK_SECRET_KEY') or 'inventory-anomaly-demo-key-change-this-in-production'

@app.before_request
def register_vercel_request_headers():
    # The Vercel Python SDK reads OIDC credentials from this request context.
    # Register headers on every Flask request before any Blob SDK operation.
    if IS_VERCEL:
        set_headers(request.headers)
# Vercel Functions have a small request-body limit; keep uploads below 4.5 MB.
app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024
MODEL_DIR = ROOT / 'models'; OUTPUT_DIR = ROOT / 'outputs'; UPLOAD_DIR = ROOT / 'uploads'
if not IS_VERCEL:
    for p in [OUTPUT_DIR, UPLOAD_DIR]: p.mkdir(exist_ok=True)
ANALYSIS_META_PATH = OUTPUT_DIR / 'current_analysis.json'
MODEL_OUTPUT_COLUMNS = {'Anomaly Score', 'anomaly_score', 'kde_score', 'gmm_score', 'kmeans_score', 'baseline_score', 'pca_1', 'pca_2', 'cluster', 'Status', 'Key Indicators', 'Recommended Action'}
BLOB_RESULTS_PATH = 'inventory-anomaly/current_results.csv'
BLOB_METADATA_PATH = 'inventory-anomaly/current_analysis.json'


def uses_blob_storage():
    return IS_VERCEL or os.environ.get('VERCEL') == '1' or any(os.environ.get(name) for name in (
        'BLOB_READ_WRITE_TOKEN', 'VERCEL_BLOB_READ_WRITE_TOKEN', 'VERCEL_OIDC_TOKEN'
    ))


def blob_credentials_configured():
    """Check whether Blob credentials can be resolved in this deployment.

    Vercel can provide OIDC credentials through the request context/header,
    so the token is not guaranteed to exist in os.environ. The Python Blob
    SDK resolves that request-scoped token itself; BLOB_STORE_ID identifies
    the connected store.
    """
    has_token = any(os.environ.get(name) for name in (
        'BLOB_READ_WRITE_TOKEN', 'VERCEL_BLOB_READ_WRITE_TOKEN'
    ))
    has_oidc_store = bool(
        os.environ.get('BLOB_STORE_ID')
        and (IS_VERCEL or os.environ.get('VERCEL_OIDC_TOKEN'))
    )
    return has_token or has_oidc_store


def blob_client():
    # Use the synchronous SDK because Flask routes are synchronous.
    from vercel.blob import sync as blob
    return blob


def read_blob(path):
    """Read a private Blob object; a missing object means no analysis yet."""
    if not blob_credentials_configured():
        return None
    blob = blob_client()
    try:
        result = blob.get_blob(path, access='private')
        return result.body if result is not None else None
    except FileNotFoundError:
        return None
    except Exception as exc:
        # A public Blob store cannot be read with access='private'. Treat this
        # as unavailable persistence so the upload response can still render
        # the analysis instead of failing the CSV request.
        if 'Cannot use private access on a public store' in str(exc):
            return None
        # The SDK raises BlobNotFoundError when a pathname has not been created.
        try:
            from vercel.blob.errors import BlobNotFoundError
        except ImportError:
            raise
        if isinstance(exc, BlobNotFoundError):
            return None
        raise


def artifacts():
    required = [MODEL_DIR/'preprocessing.pkl', MODEL_DIR/'models.pkl', MODEL_DIR/'metadata.json']
    if not all(p.exists() for p in required): raise FileNotFoundError('Model artifacts are missing. Run python train_model.py first.')
    return joblib.load(required[0]), joblib.load(required[1]), json.loads(required[2].read_text())


def current_results():
    if uses_blob_storage():
        content = read_blob(BLOB_RESULTS_PATH)
        return pd.read_csv(io.BytesIO(content)) if content is not None else pd.DataFrame()
    path = OUTPUT_DIR / 'current_results.csv'
    if not path.exists(): path = OUTPUT_DIR / 'anomaly_results.csv'
    if not path.exists(): return pd.DataFrame()
    return pd.read_csv(path)


def view_rows(df, limit=200):
    if df.empty: return []
    out = df.copy()
    if 'Date' in out:
        out['Date'] = pd.to_datetime(out['Date'], errors='coerce').dt.strftime('%Y-%m-%d')
    return out.head(limit).replace({np.nan: None}).to_dict('records')


def numeric_feature_columns(df):
    return [col for col in df.select_dtypes(include=[np.number]).columns if col not in MODEL_OUTPUT_COLUMNS]


def current_analysis_metadata():
    if uses_blob_storage():
        content = read_blob(BLOB_METADATA_PATH)
        return json.loads(content) if content is not None else {}
    if not ANALYSIS_META_PATH.exists(): return {}
    return json.loads(ANALYSIS_META_PATH.read_text())


def save_current_analysis(df, metadata):
    if uses_blob_storage():
        if not blob_credentials_configured():
            # Vercel functions are stateless. Do not block a first-time upload:
            # the upload route will render this analysis immediately and offer
            # a direct CSV download. Blob is needed only to retain it across requests.
            return False
        blob = blob_client()
        try:
            blob.put_blob(
                BLOB_RESULTS_PATH,
                df.to_csv(index=False).encode('utf-8'),
                access='private',
                allow_overwrite=True,
                content_type='text/csv',
            )
            blob.put_blob(
                BLOB_METADATA_PATH,
                json.dumps(metadata).encode('utf-8'),
                access='private',
                allow_overwrite=True,
                content_type='application/json',
            )
            return True
        except Exception as exc:
            # Do not reject a valid CSV upload because the connected Blob
            # store is public while this app intentionally requires private
            # storage. Keep the analysis in the immediate upload response.
            if 'Cannot use private access on a public store' in str(exc):
                return False
            raise
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR/'current_results.csv', index=False)
    ANALYSIS_META_PATH.write_text(json.dumps(metadata))
    return True


def render_analysis_dashboard(df, threshold, generic):
    """Render the just-completed upload even when Vercel Blob is not connected."""
    charts = chart_data(df)
    charts['threshold'] = float(threshold)
    csv_bytes = df.to_csv(index=False).encode('utf-8-sig')
    download_data_uri = 'data:text/csv;base64,' + base64.b64encode(csv_bytes).decode('ascii')
    return render_template(
        'dashboard.html', summary=summary(df), charts=charts,
        generic=generic, features=charts['features'],
        download_data_uri=download_data_uri,
        record_rows=view_rows(df, limit=len(df)),
        record_columns=[col for col in df.columns if col not in MODEL_OUTPUT_COLUMNS] + [col for col in ['Anomaly Score', 'Recommended Action'] if col in df.columns],
    )


def summary(df):
    if df.empty: return {'total':0,'normal':0,'anomalies':0,'pct':0,'avg_stock':0,'avg_sales':0,'avg_turnover':0}
    status = df.get('Status', pd.Series('NORMAL', index=df.index)).fillna('NORMAL')
    anomaly = status.eq('ANOMALY')
    def average(col, digits):
        if col not in df: return 0
        value=pd.to_numeric(df[col], errors='coerce').mean()
        return round(float(value),digits) if pd.notna(value) else 0
    return {'total':len(df),'normal':int((~anomaly).sum()),'anomalies':int(anomaly.sum()),'pct':round(float(anomaly.mean()*100),2),'avg_stock':average('Inventory Level',1),'avg_sales':average('Units Sold',1),'avg_turnover':average('Inventory_Turnover',2)}


def chart_data(df):
    data = {'status_labels':['NORMAL','ANOMALY'],'status_values':[0,0],'score_labels':[],'score_values':[],'row_labels':[],'row_scores':[],'features':[],'feature_name':None,'feature_stats':{},'category_name':None,'category_labels':[],'category_values':[],'trend_name':None,'trend_labels':[],'trend_values':[],'threshold':None}
    if df.empty: return data

    statuses = df.get('Status', pd.Series('NORMAL', index=df.index)).fillna('NORMAL').astype(str)
    data['status_values'] = [int(statuses.eq(label).sum()) for label in data['status_labels']]
    scores = pd.to_numeric(df.get('Anomaly Score', pd.Series(0, index=df.index)), errors='coerce').fillna(0).clip(0, 1)
    bins = np.linspace(0, 1, 11)
    counts, edges = np.histogram(scores, bins=bins)
    data['score_labels'] = [f'{edges[i]:.1f}–{edges[i + 1]:.1f}' for i in range(len(edges) - 1)]
    data['score_values'] = counts.astype(int).tolist()
    # A row-by-row score plot guarantees a third useful graph for every
    # analyzable CSV, including datasets with only categorical columns.
    sample_indices = np.linspace(0, len(scores) - 1, min(len(scores), 120), dtype=int)
    data['row_labels'] = [f'Row {int(index) + 1}' for index in sample_indices]
    data['row_scores'] = scores.iloc[sample_indices].round(4).tolist() if hasattr(scores, 'iloc') else np.asarray(scores)[sample_indices].round(4).tolist()

    features = numeric_feature_columns(df)
    data['features'] = features
    data['feature_name'] = features[0] if features else None
    for feature in features:
        values = pd.to_numeric(df[feature], errors='coerce')
        feature_stats = []
        for label in data['status_labels']:
            group = values[statuses.eq(label)].dropna()
            feature_stats.append(float(group.median()) if not group.empty else None)
        data['feature_stats'][feature] = feature_stats

    excluded = MODEL_OUTPUT_COLUMNS | set(features)
    categories = []
    for col in df.columns:
        if col in excluded or pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        values = df[col].fillna('Unknown').astype(str)
        unique_count = values.nunique()
        if 2 <= unique_count <= 12:
            priority = 0 if any(word in col.lower() for word in ('category','region','type','group')) else 1
            categories.append((priority, col, values))
    if categories:
        _, category_name, values = min(categories, key=lambda item: (item[0], item[1]))
        grouped = pd.DataFrame({'category':values,'anomaly':statuses.eq('ANOMALY')}).groupby('category')['anomaly'].agg(['mean','count'])
        grouped = grouped.sort_values('count', ascending=False).head(10)
        data['category_name'] = category_name
        data['category_labels'] = grouped.index.astype(str).tolist()
        data['category_values'] = (grouped['mean'] * 100).round(2).tolist()

    for col in df.columns:
        if col in MODEL_OUTPUT_COLUMNS or not ('date' in col.lower() or 'time' in col.lower() or pd.api.types.is_datetime64_any_dtype(df[col])):
            continue
        dates = pd.to_datetime(df[col], errors='coerce')
        valid = dates.notna()
        if valid.sum() < 2 or dates[valid].nunique() < 2: continue
        unique_dates = dates[valid].nunique()
        if unique_dates <= 60:
            periods = dates[valid].dt.strftime('%Y-%m-%d')
        elif unique_dates <= 180:
            periods = dates[valid].dt.to_period('W').astype(str)
        else:
            periods = dates[valid].dt.to_period('M').astype(str)
        grouped = pd.DataFrame({'period':periods,'anomaly':statuses[valid].eq('ANOMALY').to_numpy()}).groupby('period')['anomaly'].agg(['mean','count']).sort_index().tail(24)
        data['trend_name'] = col
        data['trend_labels'] = grouped.index.astype(str).tolist()
        data['trend_values'] = (grouped['mean'] * 100).round(2).tolist()
        break
    return data


def run_inference(raw, threshold=None):
    pre, models, metadata = artifacts()
    df = engineer_features(raw)
    X = pre.transform(df[FEATURE_COLUMNS])
    scores = score_models(models, X)
    threshold = float(threshold if threshold is not None else metadata['threshold'])
    for k,v in scores.items(): df[k] = v
    df['Anomaly Score'] = df['anomaly_score'].round(6)
    df['Status'] = np.where(df['anomaly_score'] >= threshold, 'ANOMALY', 'NORMAL')
    df['Key Indicators'] = df.apply(explain_record, axis=1)
    df['Recommended Action'] = df.apply(recommend_action, axis=1)
    # Derived turnover is a clear, project-specific KPI.
    df['Inventory_Turnover'] = (df['Units Sold'] / df['Inventory Level'].replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).fillna(0)
    save_current_analysis(df, {'generic':False,'threshold':threshold,'method':'Saved inventory ensemble','features':numeric_feature_columns(df)})
    return df, threshold


def run_generic_inference(raw):
    """Analyze mixed-type CSV files without requiring inventory-specific columns."""
    if len(raw) < 2:
        raise ValueError('Upload at least two data rows so the records can be compared.')

    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if df.columns.duplicated().any():
        raise ValueError('The CSV contains duplicate column names after trimming whitespace.')

    # Build model features from numeric, date, and categorical columns.
    # Original uploaded values remain untouched in the result table.
    feature_parts = []
    used_features = []
    for column in df.columns:
        series = df[column]
        nonempty = series.notna() & series.astype(str).str.strip().ne('')
        if not nonempty.any():
            continue

        numeric = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
        numeric_ratio = float(numeric[nonempty].notna().mean())
        if numeric_ratio >= .90:
            filled = numeric.fillna(numeric.median())
            feature_parts.append(filled.rename(column).to_frame())
            used_features.append(column)
            continue

        # Dates are useful numeric signals even when their source format is text.
        if any(token in column.lower() for token in ('date', 'time', 'timestamp')):
            dates = pd.to_datetime(series, errors='coerce')
            valid_dates = dates.notna()
            if valid_dates.sum() >= 2 and dates[valid_dates].nunique() >= 2:
                date_values = pd.Series(np.nan, index=df.index, dtype='float64')
                date_values.loc[valid_dates] = dates.loc[valid_dates].astype('int64').astype('float64')
                date_values = date_values.fillna(date_values.median())
                feature_parts.append(date_values.rename(column + '_timestamp').to_frame())
                used_features.append(column + '_timestamp')
                continue

        # One-hot encode small categories. For high-cardinality text/IDs,
        # use frequency encoding to avoid creating thousands of model columns.
        values = series.fillna('Unknown').astype(str).str.strip().replace('', 'Unknown')
        cardinality = int(values.nunique())
        if cardinality <= 1:
            continue
        if cardinality <= 20:
            encoded = pd.get_dummies(values, prefix=column, dtype=float)
            feature_parts.append(encoded)
            used_features.extend(encoded.columns.tolist())
        else:
            frequencies = values.map(values.value_counts(normalize=True)).astype(float)
            feature_parts.append(frequencies.rename(column + '_frequency').to_frame())
            used_features.append(column + '_frequency')

    if not feature_parts:
        raise ValueError('This CSV has no usable columns. Include at least one column with changing numeric, date, or category values.')

    feature_frame = pd.concat(feature_parts, axis=1).replace([np.inf, -np.inf], np.nan)
    feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True)).fillna(0)
    # Remove duplicate or constant model inputs; retain a safe constant feature
    # only when the entire uploaded dataset has no varying values.
    feature_frame = feature_frame.loc[:, ~feature_frame.columns.duplicated()]
    varying = feature_frame.nunique(dropna=False) > 1
    if varying.any():
        feature_frame = feature_frame.loc[:, varying]
    X = feature_frame.to_numpy(dtype=float)
    if X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError('The uploaded CSV could not be converted into usable numeric model features.')

    model = IsolationForest(n_estimators=200, contamination='auto', random_state=42, n_jobs=1)
    model.fit(X)
    raw_scores = -model.decision_function(X)
    raw_threshold = float(np.quantile(raw_scores, .95))
    minimum, maximum = float(np.min(raw_scores)), float(np.max(raw_scores))
    if maximum > minimum:
        scores = (raw_scores - minimum) / (maximum - minimum)
        threshold = float(np.clip((raw_threshold - minimum) / (maximum - minimum), 0, 1))
        status = np.where(raw_scores >= raw_threshold, 'ANOMALY', 'NORMAL')
    else:
        scores = np.zeros(len(df), dtype=float)
        threshold = 0.0
        status = np.full(len(df), 'NORMAL')

    df['Anomaly Score'] = scores.round(6)
    df['Status'] = status
    feature_names = ', '.join(map(str, used_features[:5]))
    df['Key Indicators'] = f'Compared with other rows using detected fields: {feature_names}.'
    df['Recommended Action'] = np.where(status == 'ANOMALY','Review this record and its source data.','No unusual pattern was detected.')
    save_current_analysis(df, {'generic':True,'threshold':threshold,'method':'Isolation Forest · 95th-percentile score cutoff','features':list(map(str, used_features))})
    return df, threshold

@app.context_processor
def inject(): return {'project_name':'Inventory Intelligence','source_url':'https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset'}

@app.route('/')
def index():
    try: df=current_results(); meta=artifacts()[2]
    except FileNotFoundError: df=pd.DataFrame(); meta={}
    return render_template('index.html', summary=summary(df), meta=meta)

@app.route('/dashboard')
def dashboard():
    df=current_results()
    metadata=current_analysis_metadata()
    generic=bool(metadata.get('generic',not df.empty and bool(validate_columns(df))))
    threshold=metadata.get('threshold')
    if threshold is None and not generic:
        try: threshold=artifacts()[2].get('threshold')
        except FileNotFoundError: pass
    charts=chart_data(df)
    charts['threshold']=float(threshold) if threshold is not None else None
    return render_template(
        'dashboard.html', summary=summary(df), charts=charts, generic=generic,
        features=charts['features'], record_rows=view_rows(df, limit=len(df)),
        record_columns=[col for col in df.columns if col not in MODEL_OUTPUT_COLUMNS] + [col for col in ['Anomaly Score', 'Recommended Action'] if col in df.columns],
        download_data_uri=None,
    )

def render_anomalies_table(df, temporary_analysis=False):
    """Show anomaly rows only while retaining whole-dataset summary counts."""
    status_series = df.get('Status', pd.Series('NORMAL', index=df.index)).fillna('NORMAL').astype(str).str.upper()
    anomaly_count = int(status_series.eq('ANOMALY').sum())
    normal_count = int(status_series.eq('NORMAL').sum())
    anomaly_df = df.loc[status_series.eq('ANOMALY')].copy()
    total = len(anomaly_df)
    # Keep every anomaly visible in the immediate upload response. Saved
    # datasets use pagination so large files remain usable.
    page_size = max(total, 1) if temporary_analysis else 50
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = request.args.get('page', 1, type=int) or 1
    page = min(max(1, page), total_pages)
    start = (page - 1) * page_size
    page_df = anomaly_df.iloc[start:start + page_size]
    rows = view_rows(page_df, limit=page_size)
    for row, row_id in zip(rows, page_df.index):
        row['_row_id'] = int(row_id)
        row['_row_number'] = int(row_id) + 1
    source_columns = [col for col in df.columns if col not in MODEL_OUTPUT_COLUMNS]
    columns = source_columns + [col for col in ['Anomaly Score', 'Status', 'Recommended Action'] if col in df.columns]
    download_data_uri = None
    if temporary_analysis:
        csv_bytes = anomaly_df.to_csv(index=False).encode('utf-8-sig')
        download_data_uri = 'data:text/csv;base64,' + base64.b64encode(csv_bytes).decode('ascii')
    return render_template(
        'anomalies.html', rows=rows, total=total, page=page,
        total_pages=total_pages, start_row=start + 1 if total else 0,
        end_row=start + len(rows), columns=columns,
        anomaly_count=anomaly_count, normal_count=normal_count,
        summary=summary(df), temporary_analysis=temporary_analysis,
        download_data_uri=download_data_uri,
        storage_required=uses_blob_storage() and not blob_credentials_configured()
    )


@app.route('/anomalies')
def anomalies():
    df = current_results()
    if not df.empty:
        for col in ['Product ID', 'Store ID', 'Category', 'Status']:
            val = request.args.get(col.lower().replace(' ', '_'))
            if val and col in df:
                df = df[df[col].astype(str).eq(val)]
        try:
            minimum = float(request.args.get('min_score', '0'))
            if 'Anomaly Score' in df:
                df = df[pd.to_numeric(df['Anomaly Score'], errors='coerce').fillna(0) >= minimum]
        except ValueError:
            pass
    return render_anomalies_table(df)

@app.route('/details/<int:row_id>')
def details(row_id):
    df=current_results()
    if row_id<0 or row_id>=len(df): flash('That inventory record was not found.','warning'); return redirect(url_for('anomalies'))
    return render_template('details.html', row=df.iloc[row_id].to_dict(), row_id=row_id, columns=[col for col in df.columns if col not in {'pca_1','pca_2','kde_score','gmm_score','kmeans_score','baseline_score','cluster','anomaly_score'}])

@app.route('/upload', methods=['GET','POST'])
def upload():
    if request.method=='POST':
        file=request.files.get('file')
        if not file or not file.filename.lower().endswith('.csv'): flash('Please choose a valid CSV file.','danger'); return redirect(url_for('upload'))
        try:
            # Support common spreadsheet exports and normalize headers before
            # choosing the specialized inventory model or generic CSV analysis.
            try:
                raw = pd.read_csv(file.stream, encoding='utf-8-sig', low_memory=False)
            except UnicodeDecodeError:
                file.stream.seek(0)
                raw = pd.read_csv(file.stream, encoding='cp1252', low_memory=False)

            if raw.empty:
                raise ValueError('The CSV has headers but no data rows.')
            raw.columns = [str(column).strip() for column in raw.columns]
            if any(not column for column in raw.columns):
                raise ValueError('Every CSV column must have a name.')
            if raw.columns.duplicated().any():
                duplicates = raw.columns[raw.columns.duplicated()].tolist()
                raise ValueError('Duplicate column names found: ' + ', '.join(duplicates[:5]))

            missing_inventory_columns = validate_columns(raw)
            used_generic = bool(missing_inventory_columns)
            if used_generic:
                df, threshold = run_generic_inference(raw)
            else:
                # Prefer the trained inventory ensemble. If its model artifacts
                # are absent in the deployment, still analyze this uploaded CSV
                # with the generic Isolation Forest instead of losing the rows.
                try:
                    df, threshold = run_inference(raw)
                except Exception:
                    # A CSV can have inventory-like headers but still differ
                    # from the trained model's expected schema or value types.
                    # Fall back to the general mixed-type detector so the
                    # uploaded dataset can still be analyzed.
                    df, threshold = run_generic_inference(raw)
                    used_generic = True
            # Render the just-analyzed dataframe in this same POST response.
            # This guarantees the uploaded rows are visible immediately, even
            # when Vercel Blob is not configured or a later GET request runs in
            # a different serverless instance. When Blob is configured,
            # save_current_analysis() has already persisted the same results
            # for the other tabs and future visits.
            return render_analysis_dashboard(
                df, threshold,
                generic=used_generic,
            )
        except Exception as exc:
            flash('The CSV could not be analyzed: ' + str(exc), 'danger')
            return redirect(url_for('upload'))
    return render_template('upload.html')

@app.route('/analyze')
def analyze():
    try: df, threshold=run_inference(pd.read_csv(ROOT/'data'/'retail_store_inventory.csv'))
    except Exception as exc: flash('Analysis failed: '+str(exc),'danger'); return redirect(url_for('index'))
    flash(f'Refreshed analysis for {len(df):,} observations using threshold {threshold:.3f}.','success'); return redirect(url_for('dashboard'))

@app.route('/results')
def results():
    df=current_results()
    rows=view_rows(df, 100)
    for row, row_id in zip(rows, df.head(100).index):
        row['_row_id'] = int(row_id)
        row['_row_number'] = int(row_id) + 1
    columns=[col for col in df.columns if col not in {'pca_1','pca_2','kde_score','gmm_score','kmeans_score','baseline_score','cluster','anomaly_score'}]
    return render_template('results.html', rows=rows, columns=columns, summary=summary(df))

@app.route('/blog')
def blog(): return render_template('blog.html')

@app.route('/download')
def download():
    # Give users a working page when no persistent analysis exists yet.
    # On Vercel, uploaded results must be stored in Blob to survive a new request.
    if uses_blob_storage():
        content = read_blob(BLOB_RESULTS_PATH)
        if content is None:
            flash('No saved analysis is available yet. Upload a CSV and connect Vercel Blob storage to keep results available across tabs.', 'info')
            return redirect(url_for('upload'))
        return send_file(io.BytesIO(content), as_attachment=True, download_name='inventory_anomaly_results.csv', mimetype='text/csv')
    path=OUTPUT_DIR/'current_results.csv'
    if not path.exists(): path=OUTPUT_DIR/'anomaly_results.csv'
    if not path.exists():
        flash('No analysis results are available yet. Upload a CSV file first.', 'info')
        return redirect(url_for('upload'))
    return send_file(path, as_attachment=True, download_name='inventory_anomaly_results.csv', mimetype='text/csv')

@app.errorhandler(413)
def too_large(_):
    flash('This upload is too large for the Vercel request limit. Please upload a CSV smaller than 4 MB.', 'danger')
    return redirect(url_for('upload'))

if __name__ == '__main__': app.run(host='0.0.0.0', port=5000, debug=False)
