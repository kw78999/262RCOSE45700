import {access, readdir, readFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
for (const p of ['public/index.html', 'public/styles.css', 'netlify/functions/api.mjs', 'supabase/001_shared_workspace.sql']) await access(p);
async function check(dir) {
  for (const entry of await readdir(dir, {withFileTypes:true})) {
    const p = `${dir}/${entry.name}`;
    if (entry.isDirectory()) await check(p);
    else if (/\.(mjs|js)$/.test(p)) {
      execFileSync(process.execPath, ['--check', p]);
      if (dir.startsWith('public') && /sb_secret_[A-Za-z0-9_-]{10,}/.test(await readFile(p,'utf8'))) throw Error('Server key found in public files.');
    }
  }
}
await check('public/src');
await check('netlify');
console.log('Static UI and server functions are ready. Secrets are read only at function runtime.');
