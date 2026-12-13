const {
  app,
  BrowserWindow,
  Menu,
  Tray,
  dialog,
  ipcMain,
  nativeImage,
  session,
  shell,
} = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const net = require('node:net');
const http = require('node:http');
const { spawn, execFileSync } = require('node:child_process');

const ALLOWED_PERMISSIONS = new Set([
  'media',
  'mediaKeySystem',
  'notifications',
  'clipboard-read',
  'clipboard-sanitized-write',
  'fullscreen',
]);

const DEFAULT_ENV_TEMPLATE = [
  '# Vigile Care / NeuroPulse Desktop Runtime Configuration',
  '# Saved locally in your Windows user profile directory.',
  '# Restart the app (or use Settings -> Restart Local Server) after manual edits.',
  '',
  '# GEMINI_API_KEY=',
  '# ELEVENLABS_API_KEY=',
  '# ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM',
  '# ADAPTION_API_KEY=',
  '# ADAPTION_MODEL_ID=',
  '# VIGILE_PAIR_TOKEN=',
  '',
].join('\n');

let mainWindow = null;
let settingsWindow = null;
let tray = null;
let serverProcess = null;
let activePort = null;
let isQuitting = false;
let cleanupCompleted = false;
let serverLogLines = [];

function appendLog(line) {
  const entry = `[${new Date().toISOString()}] ${line}`;
  serverLogLines.push(entry);
  if (serverLogLines.length > 150) {
    serverLogLines = serverLogLines.slice(-150);
  }
  try {
    const userDataDir = app.getPath('userData');
    fs.mkdirSync(userDataDir, { recursive: true });
    const logPath = path.join(userDataDir, 'server.log');
    if (fs.existsSync(logPath) && fs.statSync(logPath).size > 2 * 1024 * 1024) {
      fs.writeFileSync(logPath, '', 'utf8');
    }
    fs.appendFileSync(logPath, entry + '\n', 'utf8');
  } catch {
    // Ignore file log write errors
  }
}

function getUserEnvPath() {
  return path.join(app.getPath('userData'), '.env');
}

function ensureUserEnvFile() {
  const userDataDir = app.getPath('userData');
  fs.mkdirSync(userDataDir, { recursive: true });
  const envPath = getUserEnvPath();
  if (!fs.existsSync(envPath)) {
    fs.writeFileSync(envPath, DEFAULT_ENV_TEMPLATE, 'utf8');
  }
  return envPath;
}

function parseEnvContent(content) {
  const result = {};
  const lines = content.split(/\r?\n/);
  for (const rawLine of lines) {
    let line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('export ')) {
      line = line.slice(7).trim();
    }
    const eqIndex = line.indexOf('=');
    if (eqIndex <= 0) continue;
    const key = line.slice(0, eqIndex).trim();
    let value = line.slice(eqIndex + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
      (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
    ) {
      value = value.slice(1, -1).replace(/\\n/g, '\n');
    }
    if (key && value.length > 0) {
      result[key] = value;
    }
  }
  return result;
}

function loadRuntimeEnv() {
  const merged = {};

  // In unpackaged dev mode, also honor project root .env if present
  if (!app.isPackaged) {
    const devEnvPath = path.resolve(__dirname, '..', '.env');
    if (fs.existsSync(devEnvPath)) {
      Object.assign(merged, parseEnvContent(fs.readFileSync(devEnvPath, 'utf8')));
    }
  }

  const userEnvPath = ensureUserEnvFile();
  if (fs.existsSync(userEnvPath)) {
    Object.assign(merged, parseEnvContent(fs.readFileSync(userEnvPath, 'utf8')));
  }

  return merged;
}

function formatEnvValue(value) {
  if (/[\s#"']/.test(value)) {
    return `"${value.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\n/g, '\\n')}"`;
  }
  return value;
}

function saveUserEnvUpdates(updates) {
  const envPath = ensureUserEnvFile();
  const existing = fs.existsSync(envPath) ? fs.readFileSync(envPath, 'utf8') : '';
  const lines = existing ? existing.split(/\r?\n/) : [];
  const remaining = new Map(
    Object.entries(updates).filter(([, val]) => typeof val === 'string' && val.trim().length > 0)
  );

  const nextLines = lines.map((line) => {
    const trimmed = line.trim();
    const uncommented = trimmed.startsWith('#') ? trimmed.slice(1).trim() : trimmed;
    const eqIdx = uncommented.indexOf('=');
    if (eqIdx <= 0) return line;
    const key = uncommented.slice(0, eqIdx).trim();
    if (!remaining.has(key)) return line;
    const val = remaining.get(key).trim();
    remaining.delete(key);
    return `${key}=${formatEnvValue(val)}`;
  });

  for (const [key, val] of remaining.entries()) {
    nextLines.push(`${key}=${formatEnvValue(val.trim())}`);
  }

  fs.writeFileSync(envPath, nextLines.join('\n').replace(/\n{3,}/g, '\n\n'), 'utf8');
}

function resolveFfmpegPath() {
  if (process.env.FFMPEG_PATH && fs.existsSync(process.env.FFMPEG_PATH)) {
    return process.env.FFMPEG_PATH;
  }

  const binName = process.platform === 'win32' ? 'ffmpeg.exe' : 'ffmpeg';
  const candidates = [];

  try {
    const requiredPath = require('ffmpeg-static');
    if (typeof requiredPath === 'string' && requiredPath.length > 0) {
      candidates.push(requiredPath.replace(/app\.asar([\\/])/i, 'app.asar.unpacked$1'));
      candidates.push(requiredPath);
    }
  } catch {
    // Ignore if ffmpeg-static isn't installed in dev check
  }

  if (process.resourcesPath) {
    candidates.push(
      path.join(process.resourcesPath, 'app.asar.unpacked', 'node_modules', 'ffmpeg-static', binName),
      path.join(process.resourcesPath, binName)
    );
  }

  candidates.push(path.join(__dirname, '..', 'node_modules', 'ffmpeg-static', binName));

  for (const candidate of candidates) {
    if (candidate && !candidate.includes('app.asar' + path.sep) && fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return null;
}

function resolveServerPaths() {
  if (app.isPackaged && process.resourcesPath) {
    const unpackedServer = path.join(
      process.resourcesPath,
      'app.asar.unpacked',
      'dist-server',
      'server.mjs'
    );
    const unpackedDist = path.join(process.resourcesPath, 'app.asar.unpacked', 'dist');
    if (fs.existsSync(unpackedServer)) {
      return { serverEntry: unpackedServer, distDir: unpackedDist };
    }
  }

  return {
    serverEntry: path.resolve(__dirname, '..', 'dist-server', 'server.mjs'),
    distDir: path.resolve(__dirname, '..', 'dist'),
  };
}

function canConnectPort(port, host) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ port, host });
    const done = (connected) => {
      socket.removeAllListeners();
      socket.destroy();
      resolve(connected);
    };
    socket.setTimeout(150);
    socket.once('connect', () => done(true));
    socket.once('timeout', () => done(false));
    socket.once('error', () => done(false));
  });
}

function canBindExclusive(port, host) {
  return new Promise((resolve) => {
    const tester = net.createServer();
    tester.unref();
    tester.once('error', () => resolve(false));
    tester.once('listening', () => {
      tester.close(() => resolve(true));
    });
    tester.listen({ port, host, exclusive: true });
  });
}

async function isPortAvailable(port) {
  if (await canConnectPort(port, '127.0.0.1')) return false;
  if (!(await canBindExclusive(port, '0.0.0.0'))) return false;
  if (!(await canBindExclusive(port, '127.0.0.1'))) return false;
  return true;
}

async function findAvailablePort(preferredPort = 3000) {
  for (let p = preferredPort; p < preferredPort + 50; p++) {
    if (await isPortAvailable(p)) {
      return p;
    }
  }
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.once('error', reject);
    srv.listen(0, '0.0.0.0', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : preferredPort;
      srv.close(() => resolve(port));
    });
  });
}

function checkHealth(port) {
  return new Promise((resolve) => {
    const req = http.get(`http://127.0.0.1:${port}/api/health`, { timeout: 1000 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForServer(port, child, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(
        `Local server exited early (code ${child.exitCode}).\n${serverLogLines.slice(-12).join('\n')}`
      );
    }
    if (await checkHealth(port)) {
      return;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(
    `Timed out waiting for local server on port ${port}.\n${serverLogLines.slice(-12).join('\n')}`
  );
}

function killPidTreeSync(pid) {
  if (!pid) return;
  if (process.platform === 'win32') {
    try {
      execFileSync('taskkill', ['/PID', String(pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
      });
      return;
    } catch {
      // Process may already have exited
    }
  }
  try {
    process.kill(pid, 'SIGKILL');
  } catch {
    // Ignore
  }
}

async function stopServer() {
  const child = serverProcess;
  serverProcess = null;
  if (!child || child.exitCode !== null) return;

  const pid = child.pid;
  if (process.platform === 'win32') {
    await new Promise((resolve) => {
      const done = () => resolve();
      const timer = setTimeout(done, 1500);
      child.once('exit', () => {
        clearTimeout(timer);
        done();
      });
      // Kill entire Windows process tree BEFORE parent exits so child ffmpeg/cloudflared never orphan
      killPidTreeSync(pid);
    });
    return;
  }

  await new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };

    const timer = setTimeout(() => {
      killPidTreeSync(pid);
      finish();
    }, 1800);

    child.once('exit', () => {
      clearTimeout(timer);
      finish();
    });

    try {
      child.kill('SIGTERM');
    } catch {
      clearTimeout(timer);
      killPidTreeSync(pid);
      finish();
    }
  });
}

async function startServer() {
  await stopServer();

  const { serverEntry, distDir } = resolveServerPaths();
  if (!fs.existsSync(serverEntry)) {
    throw new Error(`Bundled server entry not found: ${serverEntry}`);
  }

  const userDataDir = app.getPath('userData');
  const runtimeEnv = loadRuntimeEnv();
  const preferredPort = Number(process.env.PORT || runtimeEnv.PORT || 3000);
  const port = await findAvailablePort(preferredPort);
  const ffmpegPath = resolveFfmpegPath();

  const childEnv = {
    ...process.env,
    ...runtimeEnv,
    ELECTRON_RUN_AS_NODE: '1',
    NODE_ENV: 'production',
    PORT: String(port),
    HOST: '0.0.0.0',
    VIGILE_DATA_DIR: userDataDir,
    VIGILE_DIST_DIR: distDir,
  };
  if (ffmpegPath) {
    childEnv.FFMPEG_PATH = ffmpegPath;
  }

  appendLog(
    `Starting server on port ${port} (ffmpeg=${ffmpegPath || 'PATH'}, distDir=${distDir})`
  );

  const child = spawn(process.execPath, [serverEntry], {
    cwd: userDataDir,
    env: childEnv,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  serverProcess = child;
  activePort = port;

  child.stdout?.on('data', (chunk) => {
    const text = chunk.toString('utf8').trimEnd();
    if (text) {
      for (const line of text.split(/\r?\n/)) {
        appendLog(`[server] ${line}`);
      }
    }
  });

  child.stderr?.on('data', (chunk) => {
    const text = chunk.toString('utf8').trimEnd();
    if (text) {
      for (const line of text.split(/\r?\n/)) {
        appendLog(`[server:err] ${line}`);
      }
    }
  });

  child.on('exit', (code, signal) => {
    appendLog(`Server process exited (code=${code}, signal=${signal})`);
    if (serverProcess === child) {
      serverProcess = null;
    }
  });

  await waitForServer(port, child);
  return port;
}

function isLocalAppOrigin(targetUrl) {
  if (!targetUrl || !activePort) return false;
  try {
    const parsed = new URL(targetUrl);
    return (
      (parsed.protocol === 'http:' || parsed.protocol === 'https:') &&
      (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost') &&
      Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80)) === activePort
    );
  } catch {
    return false;
  }
}

function configureSessionPermissions() {
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const originUrl = details?.requestingUrl || webContents?.getURL() || '';
    if (ALLOWED_PERMISSIONS.has(permission) && isLocalAppOrigin(originUrl)) {
      callback(true);
      return;
    }
    callback(false);
  });

  session.defaultSession.setPermissionCheckHandler((webContents, permission, requestingOrigin) => {
    const originUrl = requestingOrigin || webContents?.getURL() || '';
    return ALLOWED_PERMISSIONS.has(permission) && isLocalAppOrigin(originUrl);
  });
}

function openSecretsSettingsWindow() {
  if (settingsWindow && !settingsWindow.isDestroyed()) {
    settingsWindow.focus();
    return;
  }

  settingsWindow = new BrowserWindow({
    width: 560,
    height: 740,
    resizable: false,
    minimizable: false,
    maximizable: false,
    parent: mainWindow || undefined,
    modal: Boolean(mainWindow),
    title: 'Vigile Care — API & Server Settings',
    backgroundColor: '#F8F9FC',
    icon: path.join(__dirname, 'icon.png'),
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  settingsWindow.setMenuBarVisibility(false);
  void settingsWindow.loadFile(path.join(__dirname, 'settings.html'));
  settingsWindow.on('closed', () => {
    settingsWindow = null;
  });
}

function buildAppMenu() {
  const template = [
    {
      label: 'File',
      submenu: [
        {
          label: 'Open in Default Browser',
          click: () => {
            if (activePort) {
              void shell.openExternal(`http://127.0.0.1:${activePort}`);
            }
          },
        },
        { type: 'separator' },
        { role: 'quit', label: 'Quit Vigile Care' },
      ],
    },
    {
      label: 'Settings',
      submenu: [
        {
          label: 'API Keys & Secrets (.env)...',
          accelerator: 'CmdOrCtrl+,',
          click: () => openSecretsSettingsWindow(),
        },
        {
          label: 'Open User Data Folder',
          click: () => {
            void shell.openPath(app.getPath('userData'));
          },
        },
        { type: 'separator' },
        {
          label: 'Restart Local Server',
          click: async () => {
            try {
              const port = await startServer();
              if (mainWindow && !mainWindow.isDestroyed()) {
                await mainWindow.loadURL(`http://127.0.0.1:${port}`);
              }
            } catch (err) {
              dialog.showErrorBox(
                'Vigile Care — Server Restart Failed',
                err instanceof Error ? err.message : String(err)
              );
            }
          },
        },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function createTray() {
  if (tray) return;
  const iconPath = path.join(__dirname, 'icon.png');
  const icon = nativeImage.createFromPath(iconPath).resize({ width: 16, height: 16 });
  tray = new Tray(icon);
  tray.setToolTip('Vigile Care — ICU Monitor');
  tray.setContextMenu(
    Menu.buildFromTemplate([
      {
        label: 'Show Vigile Care',
        click: () => {
          if (mainWindow && !mainWindow.isDestroyed()) {
            if (mainWindow.isMinimized()) mainWindow.restore();
            mainWindow.show();
            mainWindow.focus();
          }
        },
      },
      {
        label: 'API Keys & Settings...',
        click: () => openSecretsSettingsWindow(),
      },
      {
        label: 'Open in Browser',
        click: () => {
          if (activePort) void shell.openExternal(`http://127.0.0.1:${activePort}`);
        },
      },
      { type: 'separator' },
      {
        label: 'Quit Vigile Care',
        click: () => app.quit(),
      },
    ])
  );
  tray.on('double-click', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

function createMainWindow(port) {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1024,
    minHeight: 700,
    show: false,
    title: 'Vigile Care — NeuroPulse ICU Monitor',
    backgroundColor: '#F8F9FC',
    icon: path.join(__dirname, 'icon.png'),
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url && !isLocalAppOrigin(url)) {
      void shell.openExternal(url);
    }
    return { action: 'deny' };
  });

  mainWindow.webContents.on('will-navigate', (event, url) => {
    if (url && !isLocalAppOrigin(url)) {
      event.preventDefault();
      void shell.openExternal(url);
    }
  });

  let shown = false;
  const showWindow = () => {
    if (shown || !mainWindow || mainWindow.isDestroyed()) return;
    shown = true;
    mainWindow.show();
  };

  mainWindow.once('ready-to-show', showWindow);
  setTimeout(showWindow, 2500);

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  void mainWindow.loadURL(`http://127.0.0.1:${port}`);
}

function registerIpcHandlers() {
  ipcMain.handle('vigile:get-app-info', () => ({
    version: app.getVersion(),
    userDataDir: app.getPath('userData'),
    envPath: getUserEnvPath(),
    port: activePort,
    serverUrl: activePort ? `http://127.0.0.1:${activePort}` : null,
    ffmpegAvailable: Boolean(resolveFfmpegPath()),
  }));

  ipcMain.handle('vigile:get-secrets-status', () => {
    const env = loadRuntimeEnv();
    const adaptionKey = (process.env.ADAPTION_API_KEY || env.ADAPTION_API_KEY || '').trim();
    const adaptionModel = (process.env.ADAPTION_MODEL_ID || env.ADAPTION_MODEL_ID || '').trim();
    return {
      geminiConfigured: Boolean((process.env.GEMINI_API_KEY || env.GEMINI_API_KEY || '').trim()),
      elevenLabsConfigured: Boolean(
        (process.env.ELEVENLABS_API_KEY || env.ELEVENLABS_API_KEY || '').trim()
      ),
      adaptionConfigured: Boolean(adaptionKey && adaptionModel),
      adaptionModelConfigured: Boolean(adaptionModel),
      pairTokenConfigured: Boolean(
        (process.env.VIGILE_PAIR_TOKEN || env.VIGILE_PAIR_TOKEN || '').trim()
      ),
      envPath: getUserEnvPath(),
    };
  });

  ipcMain.handle('vigile:save-secrets', async (_event, payload) => {
    if (payload && typeof payload === 'object') {
      const allowed = [
        'GEMINI_API_KEY',
        'ELEVENLABS_API_KEY',
        'ELEVENLABS_VOICE_ID',
        'ADAPTION_API_KEY',
        'ADAPTION_MODEL_ID',
        'VIGILE_PAIR_TOKEN',
      ];
      const filtered = {};
      for (const key of allowed) {
        if (typeof payload[key] === 'string' && payload[key].trim().length > 0) {
          filtered[key] = payload[key].trim();
        }
      }
      saveUserEnvUpdates(filtered);
    }
    const port = await startServer();
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(`http://127.0.0.1:${port}`);
    }
    return { ok: true, port };
  });

  ipcMain.handle('vigile:open-data-folder', () => shell.openPath(app.getPath('userData')));
  ipcMain.handle('vigile:restart-server', async () => {
    const port = await startServer();
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(`http://127.0.0.1:${port}`);
    }
    return { ok: true, port };
  });
  ipcMain.handle('vigile:open-external', (_event, url) => {
    if (typeof url === 'string' && /^https?:\/\//i.test(url)) {
      return shell.openExternal(url);
    }
    return false;
  });
  ipcMain.handle('vigile:close-settings-window', () => {
    if (settingsWindow && !settingsWindow.isDestroyed()) {
      settingsWindow.close();
    }
  });
}

const allowMultiInstance = process.env.VIGILE_ALLOW_MULTI_INSTANCE === '1';
const gotLock = allowMultiInstance ? true : app.requestSingleInstanceLock();

if (!gotLock) {
  app.quit();
} else {
  if (!allowMultiInstance) {
    app.on('second-instance', () => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        if (mainWindow.isMinimized()) mainWindow.restore();
        mainWindow.show();
        mainWindow.focus();
      }
    });
  }

  app.whenReady().then(async () => {
    if (process.platform === 'win32') {
      app.setAppUserModelId('com.neuropulse.vigile');
    }

    configureSessionPermissions();
    registerIpcHandlers();
    buildAppMenu();

    try {
      const port = await startServer();
      createMainWindow(port);
      createTray();
    } catch (err) {
      dialog.showErrorBox(
        'Vigile Care — Startup Failed',
        err instanceof Error ? err.message : String(err)
      );
      await stopServer();
      app.quit();
    }
  });

  app.on('window-all-closed', () => {
    if (tray) {
      tray.destroy();
      tray = null;
    }
    app.quit();
  });

  app.on('before-quit', (event) => {
    if (cleanupCompleted) return;
    isQuitting = true;
    event.preventDefault();
    void stopServer().finally(() => {
      cleanupCompleted = true;
      if (tray) {
        tray.destroy();
        tray = null;
      }
      app.quit();
    });
  });

  process.on('exit', () => {
    if (serverProcess && serverProcess.pid && serverProcess.exitCode === null) {
      killPidTreeSync(serverProcess.pid);
    }
  });
}
