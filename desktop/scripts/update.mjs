import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import { accessSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync } from 'node:fs'
import { homedir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const desktop = fileURLToPath(new URL('../', import.meta.url))
const { name, productName, version } = JSON.parse(readFileSync(path.join(desktop, 'package.json'), 'utf8'))
const isWindows = process.platform === 'win32'
const target = process.argv[2]

function run(command, args) {
  execFileSync(command, args, { cwd: desktop, stdio: 'inherit' })
}

function ensureClosed() {
  const running = [productName, 'slidenotelm-backend'].some((name) => {
    if (isWindows) {
      const image = `${name}.exe`
      const output = execFileSync('tasklist.exe', ['/FI', `IMAGENAME eq ${image}`, '/FO', 'CSV', '/NH'], { encoding: 'utf8' })
      return output.toLowerCase().includes(`"${image.toLowerCase()}"`)
    }
    try {
      execFileSync('pgrep', ['-x', name], { stdio: 'ignore' })
      return true
    } catch (error) {
      if (error.status === 1) return false
      throw error
    }
  })
  if (running) throw new Error('Wait for any jobs to finish, then quit slidenoteLM before updating.')
}

async function installWindows(release) {
  const installed = path.join(process.env.LOCALAPPDATA, 'Programs', name, `${productName}.exe`)
  run(path.join(release, `${productName}-${version}-win-x64.exe`), ['/S'])
  accessSync(installed)

  const env = { ...process.env }
  delete env.ELECTRON_RUN_AS_NODE
  const app = spawn(installed, [], { detached: true, stdio: 'ignore', env })
  await once(app, 'spawn')
  app.unref()
}

function installMac(release) {
  const buildDir = process.arch === 'arm64' ? 'mac-arm64' : 'mac'
  const bundle = `${productName}.app`
  const homeApps = path.join(homedir(), 'Applications')
  const destination = existsSync(path.join(homeApps, bundle)) ? homeApps : '/Applications'
  const installed = path.join(destination, bundle)
  mkdirSync(destination, { recursive: true })
  const staging = mkdtempSync(path.join(destination, '.slidenotelm-update-'))
  const candidate = path.join(staging, bundle)
  const previous = path.join(staging, 'previous.app')
  try {
    run('ditto', [path.join(release, buildDir, bundle), candidate])
    if (existsSync(installed)) renameSync(installed, previous)
    try {
      renameSync(candidate, installed)
    } catch (error) {
      if (existsSync(previous)) renameSync(previous, installed)
      throw error
    }
  } finally {
    // Preserve the backup if replacing and restoring the bundle both failed.
    if (existsSync(installed) || !existsSync(previous)) {
      rmSync(staging, { recursive: true, force: true })
    } else {
      console.error(`Previous app is at ${previous}`)
    }
  }
  run('open', [installed])
}

async function update() {
  const platform = target === 'win32' ? 'win' : 'mac'
  if (process.platform !== target) {
    throw new Error(`Run update:${platform} on ${target === 'win32' ? 'Windows' : 'macOS'}.`)
  }
  ensureClosed()
  const release = path.join(desktop, 'release')
  mkdirSync(release, { recursive: true })
  const output = mkdtempSync(path.join(release, 'update-'))
  try {
    run(process.execPath, [process.env.npm_execpath, 'run', `dist:${platform}`, '--',
      `--config.directories.output=${output}`])
    ensureClosed()
    if (isWindows) await installWindows(output)
    else installMac(output)
    console.log(`Updated and launched ${productName} ${version}.`)
  } finally {
    rmSync(output, { recursive: true, force: true })
  }
}

try {
  await update()
} catch (error) {
  console.error(`[update] ${error.message}`)
  process.exitCode = 1
}
