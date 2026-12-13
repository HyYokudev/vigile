import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const androidDir = __dirname;
const rootDir = path.resolve(androidDir, '..');

function parseJavaMajorVersion(javaExe) {
  const probe = spawnSync(javaExe, ['-version'], { encoding: 'utf8' });
  const text = `${probe.stdout ?? ''}\n${probe.stderr ?? ''}`;
  const match = text.match(/version\s+"(\d+)(?:\.(\d+))?/i);
  if (!match) return null;
  const major = Number(match[1]);
  return Number.isFinite(major) ? major : null;
}

function findCompatibleJavaHome() {
  const candidates = [];
  if (process.env.JAVA_HOME) {
    candidates.push(process.env.JAVA_HOME);
  }
  if (process.platform === 'win32') {
    candidates.push(
      'C:\\Program Files\\Android\\Android Studio\\jbr',
      'C:\\Program Files\\Java\\jdk-21',
      'C:\\Program Files\\Java\\jdk-17'
    );
    const vendorRoots = [
      'C:\\Program Files\\Eclipse Adoptium',
      'C:\\Program Files\\Microsoft',
      'C:\\Program Files\\Zulu',
      'C:\\Program Files\\Amazon Corretto',
      'C:\\Program Files\\Java',
    ];
    for (const root of vendorRoots) {
      if (!fs.existsSync(root)) continue;
      try {
        for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
          if (entry.isDirectory()) {
            candidates.push(path.join(root, entry.name));
          }
        }
      } catch {
        // Ignore unreadable vendor directories
      }
    }
  }

  const exeName = process.platform === 'win32' ? 'java.exe' : 'java';
  const seen = new Set();
  for (const dir of candidates) {
    const resolved = path.resolve(dir);
    if (seen.has(resolved)) continue;
    seen.add(resolved);

    const javaExe = path.join(resolved, 'bin', exeName);
    if (!fs.existsSync(javaExe)) continue;

    const major = parseJavaMajorVersion(javaExe);
    // AGP 9 / Gradle 9 supports Java 17..25 (Java 26/27 break Gradle bytecode tooling)
    if (major !== null && major >= 17 && major <= 25) {
      return { javaHome: resolved, major };
    }
  }
  return null;
}

function findAndroidSdk() {
  const candidates = [
    process.env.ANDROID_HOME,
    process.env.ANDROID_SDK_ROOT,
    process.platform === 'win32' && process.env.LOCALAPPDATA
      ? path.join(process.env.LOCALAPPDATA, 'Android', 'Sdk')
      : null,
  ].filter(Boolean);

  for (const dir of candidates) {
    if (fs.existsSync(dir)) {
      return path.resolve(dir);
    }
  }
  return null;
}

const javaInfo = findCompatibleJavaHome();
if (!javaInfo) {
  console.error('[mobile:apk] No compatible JDK (Java 17..25) found for Android Gradle build.');
  process.exit(1);
}

const androidSdk = findAndroidSdk();
if (!androidSdk) {
  console.error('[mobile:apk] Android SDK directory not found. Set ANDROID_HOME.');
  process.exit(1);
}

const env = {
  ...process.env,
  JAVA_HOME: javaInfo.javaHome,
  ANDROID_HOME: androidSdk,
  ANDROID_SDK_ROOT: androidSdk,
  PATH: `${path.join(javaInfo.javaHome, 'bin')}${path.delimiter}${process.env.PATH ?? ''}`,
};

console.log(`[mobile:apk] Using JAVA_HOME=${javaInfo.javaHome} (Java ${javaInfo.major})`);
console.log(`[mobile:apk] Using ANDROID_HOME=${androidSdk}`);

const gradleArgs = ['assembleDebug', '--no-daemon', '--console=plain'];
const result =
  process.platform === 'win32'
    ? spawnSync('cmd.exe', ['/c', 'gradlew.bat', ...gradleArgs], {
        cwd: androidDir,
        env,
        stdio: 'inherit',
      })
    : spawnSync('./gradlew', gradleArgs, {
        cwd: androidDir,
        env,
        stdio: 'inherit',
      });

if (result.error) {
  console.error('[mobile:apk] Failed to invoke Gradle wrapper:', result.error);
  process.exit(1);
}
if ((result.status ?? 1) !== 0) {
  process.exit(result.status ?? 1);
}

const builtApk = path.resolve(
  androidDir,
  'app',
  'build',
  'outputs',
  'apk',
  'debug',
  'app-debug.apk'
);
if (!fs.existsSync(builtApk)) {
  console.error(`[mobile:apk] Expected APK missing at ${builtApk}`);
  process.exit(1);
}

const releaseDir = path.resolve(rootDir, 'release');
fs.mkdirSync(releaseDir, { recursive: true });
const outApk = path.join(releaseDir, 'VigileCare-mobile-debug.apk');
fs.copyFileSync(builtApk, outApk);

const sizeMb = (fs.statSync(outApk).size / (1024 * 1024)).toFixed(2);
console.log(`[mobile:apk] Built and copied APK -> ${outApk} (${sizeMb} MB)`);
