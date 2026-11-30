const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('slidenoteDesktop', {
  openConfigurationFolder: () => ipcRenderer.send('desktop:open-configuration-folder'),
  setTheme: (theme) => ipcRenderer.send('desktop:set-theme', theme),
})
