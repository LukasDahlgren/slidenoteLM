const { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, session, shell } = require('electron')
const { spawn } = require('node:child_process')
const { randomBytes } = require('node:crypto')
const { createWriteStream, mkdirSync, writeFileSync } = require('node:fs')
const path = require('node:path')
const { createInterface } = require('node:readline')

const root = path.resolve(__dirname, '..')
const port = Number(process.env.SLIDENOTELM_DESKTOP_PORT ?? 43821)
const origin = `http://127.0.0.1:${port}`
const token = randomBytes(32).toString('hex')
const isMac = process.platform === 'darwin'
if (!app.isPackaged) app.setName('slidenoteLM Development')

let backend
let window
let quitting = false

function startBackend(profile, logPath) {
  const backendName = process.platform === 'win32' ? 'slidenotelm-backend.exe' : 'slidenotelm-backend'
  const executable = app.isPackaged
    ? path.join(process.resourcesPath, 'backend', backendName)
    : path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
  const args = app.isPackaged ? [] : ['-u', path.join(__dirname, 'server.py')]
  const frontend = app.isPackaged
    ? path.join(process.resourcesPath, 'frontend')
    : path.join(root, 'frontend', 'dist')

  const log = createWriteStream(logPath)
  log.on('error', (error) => console.error(error.message))
  const backendEnv = { ...process.env }
  if (isMac) {
    // Finder launches may omit Homebrew from PATH.
    backendEnv.PATH = [backendEnv.PATH, '/opt/homebrew/bin', '/usr/local/bin']
      .filter(Boolean).join(path.delimiter)
  }
  const child = spawn(executable, args, {
    cwd: app.isPackaged ? profile : root,
    windowsHide: true,
    env: {
      ...backendEnv,
      PYTHONPATH: app.isPackaged ? '' : root,
      SLIDENOTELM_DESKTOP_PORT: String(port),
      SLIDENOTELM_DESKTOP_TOKEN: token,
      SLIDENOTELM_DESKTOP_PROFILE: profile,
      SLIDENOTELM_DESKTOP_FRONTEND: frontend,
    },
  })
  backend = child
  child.stdin.on('error', () => {})
  child.stdout.pipe(log, { end: false })
  child.stderr.pipe(log, { end: false })
  child.once('close', () => log.end())

  return new Promise((resolve, reject) => {
    const lines = createInterface({ input: child.stdout })
    const timer = setTimeout(() => {
      lines.close()
      reject(new Error('The local backend did not start within 30 seconds.'))
    }, 30_000)
    lines.on('line', (line) => {
      if (line.trim() !== 'SLIDENOTELM_READY') return
      clearTimeout(timer)
      lines.close()
      resolve()
    })
    child.once('error', (error) => {
      clearTimeout(timer)
      reject(error)
    })
    child.once('exit', (code) => {
      backend = undefined
      clearTimeout(timer)
      const message = `The local backend stopped (exit code ${code}).`
      reject(new Error(message))
      if (window && !quitting) {
        dialog.showErrorBox('slidenoteLM backend stopped', `${message}\n\nLog: ${logPath}`)
        app.quit()
      }
    })
  })
}

async function launch() {
  const profile = app.getPath('userData')
  const logPath = path.join(profile, 'backend.log')
  try {
    if (!Number.isInteger(port) || port < 1024 || port > 65535) {
      throw new Error('SLIDENOTELM_DESKTOP_PORT must be an integer from 1024 to 65535.')
    }
    mkdirSync(profile, { recursive: true })
    try {
      writeFileSync(path.join(profile, '.env'),
        '# Restart slidenoteLM after editing this file.\n# GROQ_API_KEY=\n# GEMINI_API_KEY=\n',
        { flag: 'wx', mode: 0o600 })
    } catch (error) {
      if (error.code !== 'EEXIST') throw error
    }
    await startBackend(profile, logPath)
    if (quitting) return

    const { webRequest } = session.defaultSession
    const filter = { urls: [`${origin}/*`] }
    webRequest.onBeforeSendHeaders(filter, (details, callback) => {
      callback({ requestHeaders: { ...details.requestHeaders, 'X-SlidenoteLM-Desktop': token } })
    })
    webRequest.onHeadersReceived(filter, (details, callback) => {
      callback({ responseHeaders: {
        ...details.responseHeaders,
        'Content-Security-Policy': [
          "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        ],
      } })
    })
    session.defaultSession.setPermissionRequestHandler((_contents, _permission, callback) => callback(false))
    session.defaultSession.setPermissionCheckHandler(() => false)

    const useWindowControlsOverlay = process.platform === 'win32'
    const overlayHeight = useWindowControlsOverlay ? 32 : 0
    Menu.setApplicationMenu(useWindowControlsOverlay ? null : Menu.buildFromTemplate([
      ...(isMac ? [{ role: 'appMenu' }] : []),
      {
        label: 'File',
        submenu: [
          { label: 'Open Configuration Folder', click: () => void shell.openPath(profile) },
          ...(isMac ? [] : [{ type: 'separator' }, { role: 'quit' }]),
        ],
      },
      { role: 'editMenu' },
      { role: 'viewMenu' },
    ]))

    window = new BrowserWindow({
      useContentSize: true,
      width: 420,
      height: 444 + overlayHeight,
      minWidth: 360,
      minHeight: 340,
      show: false,
      title: 'slidenoteLM',
      ...(useWindowControlsOverlay && {
        titleBarStyle: 'hidden',
        titleBarOverlay: {
          color: '#00000000',
          symbolColor: nativeTheme.shouldUseDarkColors ? '#edf0f5' : '#18191c',
          height: overlayHeight,
        },
      }),
      webPreferences: {
        ...(useWindowControlsOverlay && { preload: path.join(__dirname, 'preload.cjs') }),
        nodeIntegration: false,
        contextIsolation: true,
        sandbox: true,
      },
    })
    if (useWindowControlsOverlay) {
      const isAppRenderer = (event) =>
        window && event.senderFrame === window.webContents.mainFrame &&
        new URL(event.senderFrame.url).origin === origin

      ipcMain.on('desktop:open-configuration-folder', async (event) => {
        if (!isAppRenderer(event)) return
        const error = await shell.openPath(profile)
        if (error && window) await dialog.showMessageBox(window, {
          type: 'error',
          message: 'Could not open the configuration folder',
          detail: error,
        })
      })
      ipcMain.on('desktop:set-theme', (event, theme) => {
        if (!isAppRenderer(event) || (theme !== 'light' && theme !== 'dark')) return
        window.setTitleBarOverlay({ symbolColor: theme === 'dark' ? '#edf0f5' : '#18191c' })
      })
    }
    window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
    const limitNavigation = (event, url) => {
      if (new URL(url).origin !== origin) event.preventDefault()
    }
    window.webContents.on('will-navigate', limitNavigation)
    window.webContents.on('will-redirect', limitNavigation)
    window.once('ready-to-show', () => window?.show())
    window.on('closed', () => { window = undefined })
    await window.loadURL(origin)
  } catch (error) {
    if (quitting) return
    dialog.showErrorBox('Could not start slidenoteLM', `${error.message}\n\nBackend log: ${logPath}`)
    app.quit()
  }
}

if (!app.requestSingleInstanceLock()) {
  app.quit()
} else {
  app.on('second-instance', () => {
    if (window?.isMinimized()) window.restore()
    window?.focus()
  })
  app.on('window-all-closed', () => app.quit())
  app.on('before-quit', (event) => {
    if (!backend) return
    event.preventDefault()
    if (quitting) return
    quitting = true
    const child = backend
    const timer = setTimeout(() => child.kill(), 10_000)
    child.once('close', () => {
      clearTimeout(timer)
      app.quit()
    })
    child.stdin.end()
  })
  void app.whenReady().then(launch)
}
