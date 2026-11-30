delete process.env.ELECTRON_RUN_AS_NODE
process.argv.splice(2, 0, '.')
require('electron/cli.js')
