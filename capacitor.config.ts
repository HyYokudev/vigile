import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'com.neuropulse.vigile',
  appName: 'Vigile Care',
  webDir: 'dist',
  server: {
    hostname: 'localhost',
    androidScheme: 'http',
    iosScheme: 'capacitor',
    cleartext: true,
  },
  android: {
    allowMixedContent: true,
    captureInput: true,
    webContentsDebuggingEnabled: true,
  },
  ios: {
    scheme: 'Vigile Care',
    contentInset: 'automatic',
    allowsLinkPreview: false,
    limitsNavigationsToAppBoundDomains: false,
  },
};

export default config;
