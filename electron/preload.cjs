const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('vigileDesktop', {
  isDesktop: true,
  platform: process.platform,
  getAppInfo: () => ipcRenderer.invoke('vigile:get-app-info'),
  getSecretsStatus: () => ipcRenderer.invoke('vigile:get-secrets-status'),
  saveSecrets: (payload) => ipcRenderer.invoke('vigile:save-secrets', payload),
  openDataFolder: () => ipcRenderer.invoke('vigile:open-data-folder'),
  restartServer: () => ipcRenderer.invoke('vigile:restart-server'),
  openExternal: (url) => ipcRenderer.invoke('vigile:open-external', url),
  closeSettingsWindow: () => ipcRenderer.invoke('vigile:close-settings-window'),
});
