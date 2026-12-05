
/* Persistent manual theme preference; defaults to the operating-system setting. */
(function () {
  const root = document.documentElement;
  let saved = null;
  try { saved = localStorage.getItem('inventory-ui-theme'); } catch (_) {}
  if (saved === 'light' || saved === 'dark') root.setAttribute('data-theme', saved);

  document.addEventListener('DOMContentLoaded', function () {
    const toggle = document.getElementById('themeToggle');
    if (!toggle) return;
    const icon = toggle.querySelector('i');
    function currentTheme() {
      return root.getAttribute('data-theme') ||
        (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    }
    function sync() {
      const dark = currentTheme() === 'dark';
      if (icon) icon.className = dark ? 'bi bi-sun' : 'bi bi-moon-stars';
      toggle.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
      toggle.setAttribute('title', dark ? 'Switch to light theme' : 'Switch to dark theme');
    }
    sync();
    toggle.addEventListener('click', function () {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('inventory-ui-theme', next); } catch (_) {}
      sync();
    });
  });
})();

document.addEventListener('DOMContentLoaded',()=>{const table=document.querySelector('#anomalyTable');if(!table||document.querySelector('#clearFilters'))return;const search=document.querySelector('#tableSearch'),status=document.querySelector('#statusFilter'),score=document.querySelector('#scoreFilter');const filter=()=>{const q=(search.value||'').toLowerCase(),s=status.value,min=parseFloat(score.value||0);table.querySelectorAll('tbody tr').forEach(row=>{const text=row.innerText.toLowerCase(),okText=!q||text.includes(q),okStatus=!s||row.dataset.status===s,okScore=parseFloat(row.dataset.score||0)>=min;row.style.display=okText&&okStatus&&okScore?'':'none';});};[search,status,score].forEach(x=>x&&x.addEventListener('input',filter));});