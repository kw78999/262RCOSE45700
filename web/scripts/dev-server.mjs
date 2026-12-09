import http from 'node:http';
import {readFile} from 'node:fs/promises';
import path from 'node:path';
import {Readable} from 'node:stream';
import {createHandler} from '../netlify/lib/service.mjs';
const root=path.resolve('public'),port=Number(process.env.PORT||4175);
const temporary=process.argv.includes('--test-db');
let local;
if(temporary){const {createTestDatabase}=await import('../tests/support/database.mjs');local=await createTestDatabase();}
const handler=createHandler(local?{env:local.env,rpc:local.rpc}:{});
const types={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.svg':'image/svg+xml'};
const server=http.createServer(async(req,res)=>{
  try{
    const url=new URL(req.url,`http://${req.headers.host}`);
    if(url.pathname.startsWith('/api/')){
      const request=new Request(url,{method:req.method,headers:req.headers,...(!['GET','HEAD'].includes(req.method)?{body:Readable.toWeb(req),duplex:'half'}:{})});
      const response=await handler(request);res.writeHead(response.status,Object.fromEntries(response.headers));res.end(Buffer.from(await response.arrayBuffer()));return;
    }
    const file=path.resolve(root,'.'+(url.pathname==='/'?'/index.html':decodeURIComponent(url.pathname)));
    if(!file.startsWith(root+path.sep)){res.writeHead(403);res.end();return;}
    let data=await readFile(file);
    if(temporary&&file.endsWith('index.html'))data=Buffer.from(data.toString().replace('<body>','<body><div style="background:#fff0c8;padding:8px;text-align:center;font:13px sans-serif">임시 로컬 검증 DB · 실제 배포 데이터가 아닙니다</div>'));
    res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream','Cache-Control':'no-store'});res.end(data);
  }catch{res.writeHead(404);res.end('Not found');}
});
server.listen(port,'127.0.0.1',()=>{
  console.log(`NPU Lab: http://127.0.0.1:${port}`);
  if(temporary)console.log('Temporary in-memory test database. Edit code: local-test-editor-code-2026');
});
async function close(){server.close();if(local)await local.db.close();process.exit(0);}
process.on('SIGTERM',close);process.on('SIGINT',close);
