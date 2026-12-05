document.addEventListener('DOMContentLoaded', function () {
  const dataElement = document.getElementById('dashboard-data');
  const errorBox = document.getElementById('dashboardChartError');
  const showError = function (message) {
    if (!errorBox) return;
    errorBox.textContent = message;
    errorBox.classList.remove('d-none');
  };
  if (!dataElement) return;
  if (typeof window.Chart === 'undefined') {
    showError('Charts could not load. Please refresh the page and check your internet connection.');
    return;
  }

  let data;
  try {
    data = JSON.parse(dataElement.textContent || '{}');
  } catch (error) {
    showError('The uploaded dataset chart data could not be read. Please upload the CSV again.');
    return;
  }

  const green = '#0f9d6b';
  const red = '#dc5252';
  const blue = '#2563eb';
  const blueSoft = 'rgba(37,99,235,.72)';
  const grid = 'rgba(148,163,184,.18)';
  const tick = '#64748b';
  const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 350 },
    plugins: { legend: { display: false }, tooltip: { displayColors: false } },
    scales: {
      x: { grid: { display: false }, ticks: { color: tick, autoSkip: true, maxRotation: 35 } },
      y: { beginAtZero: true, grid: { color: grid }, ticks: { color: tick, precision: 0 } }
    }
  };

  function draw(id, config) {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    try {
      new Chart(canvas.getContext('2d'), config);
    } catch (error) {
      showError('One of the dashboard charts could not be displayed. Please refresh or upload the CSV again.');
    }
  }

  const statusLabels = Array.isArray(data.status_labels) ? data.status_labels : ['NORMAL', 'ANOMALY'];
  const statusValues = Array.isArray(data.status_values) ? data.status_values : [0, 0];
  draw('statusChart', {
    type: 'bar',
    data: { labels: statusLabels, datasets: [{
      label: 'Records', data: statusValues,
      backgroundColor: statusLabels.map(label => String(label).toUpperCase() === 'ANOMALY' ? red : green),
      borderRadius: 8, maxBarThickness: 76
    }] },
    options: {
      ...baseOptions,
      plugins: { ...baseOptions.plugins, tooltip: { callbacks: { label: item => item.formattedValue + ' records' } } },
      scales: { ...baseOptions.scales, y: { ...baseOptions.scales.y, title: { display: true, text: 'Number of records', color: tick } } }
    }
  });

  draw('scoreChart', {
    type: 'bar',
    data: { labels: data.score_labels || [], datasets: [{
      label: 'Records', data: data.score_values || [], backgroundColor: blueSoft,
      borderColor: blue, borderWidth: 1, borderRadius: 5, maxBarThickness: 42
    }] },
    options: {
      ...baseOptions,
      plugins: { ...baseOptions.plugins, tooltip: { callbacks: { label: item => item.formattedValue + ' records' } } },
      scales: {
        ...baseOptions.scales,
        x: { ...baseOptions.scales.x, title: { display: true, text: 'Anomaly score range', color: tick } },
        y: { ...baseOptions.scales.y, title: { display: true, text: 'Number of records', color: tick } }
      }
    }
  });

  const featureSelect = document.getElementById('featureSelect');
  const featureCanvas = document.getElementById('featureComparisonChart');
  if (featureSelect && featureCanvas) {
    const featureStats = data.feature_stats || {};
    const selectedFeature = featureSelect.value;
    const featureChart = new Chart(featureCanvas.getContext('2d'), {
      type: 'bar',
      data: { labels: statusLabels, datasets: [{
        label: 'Median value', data: featureStats[selectedFeature] || [],
        backgroundColor: [green, red], borderRadius: 7, maxBarThickness: 76
      }] },
      options: {
        ...baseOptions,
        scales: { ...baseOptions.scales, y: {
          ...baseOptions.scales.y, beginAtZero: false,
          title: { display: true, text: selectedFeature, color: tick }
        } }
      }
    });
    featureSelect.addEventListener('change', function () {
      const feature = featureSelect.value;
      featureChart.data.datasets[0].data = featureStats[feature] || [];
      featureChart.options.scales.y.title.text = feature;
      featureChart.update();
      const title = document.getElementById('featureChartTitle');
      if (title) title.textContent = 'Median ' + feature + ' for normal and flagged records.';
    });
  }

  if (Array.isArray(data.category_labels) && data.category_labels.length) {
    draw('categoryChart', {
      type: 'bar',
      data: { labels: data.category_labels, datasets: [{
        label: 'Anomaly rate', data: data.category_values || [],
        backgroundColor: blueSoft, borderColor: blue, borderWidth: 1, borderRadius: 5
      }] },
      options: {
        ...baseOptions, indexAxis: 'y',
        scales: {
          x: { ...baseOptions.scales.y, max: 100, ticks: { color: tick, callback: value => value + '%' }, title: { display: true, text: 'Anomaly rate (%)', color: tick } },
          y: { ...baseOptions.scales.x }
        },
        plugins: { ...baseOptions.plugins, tooltip: { callbacks: { label: item => item.formattedValue + '% anomaly rate' } } }
      }
    });
  }

  if (Array.isArray(data.trend_labels) && data.trend_labels.length) {
    draw('trendChart', {
      type: 'line',
      data: { labels: data.trend_labels, datasets: [{
        label: 'Anomaly rate', data: data.trend_values || [],
        borderColor: blue, backgroundColor: 'rgba(37,99,235,.12)',
        fill: true, tension: .28, pointRadius: 3, pointHoverRadius: 5
      }] },
      options: {
        ...baseOptions,
        scales: { ...baseOptions.scales, y: {
          ...baseOptions.scales.y, max: 100,
          ticks: { color: tick, callback: value => value + '%' },
          title: { display: true, text: 'Anomaly rate (%)', color: tick }
        } }
      }
    });
  }
});
