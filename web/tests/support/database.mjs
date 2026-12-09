import {PGlite} from '@electric-sql/pglite';
import {readFile} from 'node:fs/promises';
import {createSupabase} from '../../netlify/lib/service.mjs';
export async function createTestDatabase() {
  const db=new PGlite();
  await db.exec('create role anon; create role authenticated; create role service_role bypassrls;');
  const migration=await readFile(new URL('../../supabase/001_shared_workspace.sql',import.meta.url),'utf8');
  await db.exec(migration);
  const env={SUPABASE_URL:'https://test.supabase.co',SUPABASE_SECRET_KEY:'test-only-not-a-real-secret',TEAM_EDIT_KEY:'local-test-editor-code-2026'};
  const rpc=createSupabase(env,async(url,options)=>{
    const args=JSON.parse(options.body);
    try{
      let response;
      if(url.endsWith('/npu_read_workspace'))response=await db.query('select public.npu_read_workspace($1) as value',[args.p_editor]);
      else if(url.endsWith('/npu_apply_changes'))response=await db.query('select public.npu_apply_changes($1::jsonb,$2::jsonb,$3::integer) as value',[
        JSON.stringify(args.p_changes),args.p_presets===null?null:JSON.stringify(args.p_presets),args.p_presets_version]);
      else throw Error('Unknown test RPC');
      return Response.json(response.rows[0].value);
    }catch(e){return Response.json({message:e.message,code:e.code},{status:400});}
  });
  return {db,env,rpc,migration};
}
