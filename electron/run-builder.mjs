import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

function ensureBinary(checkPath, installScript, label) {
  if (fs.existsSync(checkPath)) return;
  if (!fs.existsSync(installScript)) {
    throw new Error(`[run-builder] Missing ${label} binary and install script (${installScript}).`);
  }
  console.log(`[run-builder] Downloading ${label} runtime binary...`);
  const res = spawnSync(process.execPath, [installScript], {
    cwd: path.dirname(installScript),
    stdio: 'inherit',
  });
  if (res.status !== 0 || !fs.existsSync(checkPath)) {
    throw new Error(`[run-builder] Failed to install ${label} binary.`);
  }
}

function isFileLocked(filePath) {
  if (!fs.existsSync(filePath)) return false;
  try {
    const fd = fs.openSync(filePath, 'r+');
    fs.closeSync(fd);
    return false;
  } catch (err) {
    return err?.code === 'EBUSY' || err?.code === 'EPERM' || err?.code === 'EACCES';
  }
}

ensureBinary(
  path.resolve(rootDir, 'node_modules', 'electron', 'dist', process.platform === 'win32' ? 'electron.exe' : 'electron'),
  path.resolve(rootDir, 'node_modules', 'electron', 'install.js'),
  'Electron'
);

ensureBinary(
  path.resolve(rootDir, 'node_modules', 'ffmpeg-static', process.platform === 'win32' ? 'ffmpeg.exe' : 'ffmpeg'),
  path.resolve(rootDir, 'node_modules', 'ffmpeg-static', 'install.js'),
  'ffmpeg-static'
);

const args = [...process.argv.slice(2)];
const hasCustomArtifactName = args.some((arg) => arg.includes('portable.artifactName'));
const isWinPortableBuild = args.includes('--win') && !args.includes('--dir');

if (isWinPortableBuild && !hasCustomArtifactName) {
  const defaultExe = path.resolve(rootDir, 'release', 'VigileCare-Desktop-Portable.exe');
  if (isFileLocked(defaultExe)) {
    let fallbackName = 'VigileCare-Desktop-Portable-latest.exe';
    const latestExe = path.resolve(rootDir, 'release', fallbackName);
    if (isFileLocked(latestExe)) {
      fallbackName = `VigileCare-Desktop-Portable-${Date.now()}.exe`;
    }
    console.log(
      `[run-builder] ${defaultExe} is currently locked by a running instance; building into release/${fallbackName} instead.`
    );
    args.push(`-c.portable.artifactName=${fallbackName}`);
  }
}

const builderCli = path.resolve(rootDir, 'node_modules', 'electron-builder', 'cli.js');

const env = {
  ...process.env,
  CSC_IDENTITY_AUTO_DISCOVERY: 'false',
};

const result = spawnSync(process.execPath, [builderCli, ...args], {
  cwd: rootDir,
  env,
  stdio: 'inherit',
});

if (result.error) {
  console.error('[run-builder] Failed to invoke electron-builder:', result.error);
  process.exit(1);
}
process.exit(result.status ?? 1);
