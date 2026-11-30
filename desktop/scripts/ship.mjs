import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const desktop = fileURLToPath(new URL('../', import.meta.url))
const root = fileURLToPath(new URL('../../', import.meta.url))
const [mode = 'patch', ...extra] = process.argv.slice(2)

function git(...args) {
  return execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim()
}

function run(command, args, cwd = root) {
  execFileSync(command, args, { cwd, stdio: 'inherit' })
}

function version() {
  return JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version
}

function ship() {
  if (extra.length || !['patch', 'minor', 'major', '--resume'].includes(mode)) {
    throw new Error('Usage: npm run ship -- [patch | minor | major | --resume]')
  }
  if (git('branch', '--show-current') !== 'main') {
    throw new Error('Run ship from the main branch.')
  }
  if (git('status', '--porcelain')) {
    throw new Error('Commit the changes you want to ship and start with a clean working tree.')
  }
  git('remote', 'get-url', 'origin')

  const npm = process.env.npm_execpath
  run(process.execPath, [npm, 'run', 'build'], desktop)
  if (mode !== '--resume') {
    run(process.execPath, [npm, 'version', mode, '--no-git-tag-version'], desktop)
  }

  const tag = `v${version()}`
  if (git('tag', '--list', tag)) {
    if (mode !== '--resume' || git('rev-list', '-1', tag) !== git('rev-parse', 'HEAD')) {
      throw new Error(`${tag} already exists. Check the release version and tag before retrying.`)
    }
  } else {
    if (mode !== '--resume') {
      run('git', ['add', '--', 'desktop/package.json', 'desktop/package-lock.json'])
      run('git', ['commit', '-m', `chore: release ${tag}`])
    }
    run('git', ['tag', '-a', tag, '-m', `slidenoteLM ${tag}`])
  }

  run('git', ['push', '--atomic', 'origin', 'HEAD:refs/heads/main', `refs/tags/${tag}`])
  console.log(`Pushed ${tag}. Follow the desktop build and release in GitHub Actions.`)
}

try {
  ship()
} catch (error) {
  console.error(`[ship] ${error.message}`)
  process.exitCode = 1
}
