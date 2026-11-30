;(function () {
  try {
    const saved = localStorage.getItem('slidenotelm:theme')
    const theme =
      saved === 'dark' || saved === 'light'
        ? saved
        : window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
          ? 'dark'
          : 'light'
    document.documentElement.setAttribute('data-theme', theme)
  } catch {
    // Fall back to the default styles when storage is unavailable.
  }
})()
