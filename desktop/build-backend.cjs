const { spawnSync } = require('node:child_process')
const path = require('node:path')

const targetPlatform = process.argv[2] ?? process.platform
if (targetPlatform !== process.platform) {
  console.error(`Build the ${targetPlatform} desktop installer on that operating system.`)
  process.exit(1)
}

const macArch = { arm64: 'arm64', x64: 'x86_64' }[process.arch]
if (targetPlatform === 'darwin' && !macArch) {
  console.error('The macOS installer requires an arm64 or x64 build environment.')
  process.exit(1)
}

const root = path.resolve(__dirname, '..')
const python = path.join(
  root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python',
)

const result = spawnSync(python, [
  '-m', 'PyInstaller', '--noconfirm', '--onedir', '--noupx',
  '--paths', root,
  '--name', 'slidenotelm-backend',
  '--distpath', path.join(__dirname, 'build'),
  '--workpath', path.join(__dirname, 'build', 'work'),
  '--specpath', path.join(__dirname, 'build'),
  '--hidden-import', 'uvicorn.loops.asyncio',
  '--hidden-import', 'uvicorn.protocols.http.h11_impl',
  '--hidden-import', 'uvicorn.lifespan.on',
  ...(targetPlatform === 'darwin' ? ['--target-arch', macArch] : []),
  path.join(__dirname, 'server.py'),
], { cwd: root, stdio: 'inherit', windowsHide: true })

if (result.error) console.error(result.error.message)
process.exitCode = result.status ?? 1
