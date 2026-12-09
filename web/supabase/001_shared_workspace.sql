-- NPU Lab: run once in your NEW Supabase project's SQL Editor.
-- All writes go through authenticated Netlify Functions. No browser DB access.
begin;

create table if not exists public.npu_experiments (
  id uuid primary key,
  title text not null,
  purpose text not null default '',
  environment jsonb not null default '{}'::jsonb,
  author text not null default '',
  published boolean not null default false,
  archived boolean not null default false,
  version integer not null default 1 check (version > 0),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.npu_results (
  experiment_id uuid not null references public.npu_experiments(id) on delete cascade,
  row_index integer not null check (row_index >= 0),
  payload jsonb not null check (jsonb_typeof(payload) = 'object'),
  primary key (experiment_id, row_index)
);

create table if not exists public.npu_presets (
  id integer primary key check (id = 1),
  payload jsonb not null,
  version integer not null default 1 check (version > 0)
);
insert into public.npu_presets(id,payload)
values (1,'{"model":[],"npu":["FuriosaAI RNGD"],"sdk":[]}'::jsonb)
on conflict(id) do nothing;

alter table public.npu_experiments enable row level security;
alter table public.npu_results enable row level security;
alter table public.npu_presets enable row level security;
revoke all on public.npu_experiments, public.npu_results, public.npu_presets from public, anon, authenticated;
grant select, insert, update, delete on public.npu_experiments, public.npu_results, public.npu_presets to service_role;

-- One SQL statement produces a consistent snapshot of metadata and result rows.
create or replace function public.npu_read_workspace(p_editor boolean default false)
returns jsonb language sql stable security invoker set search_path = '' as $$
  select jsonb_build_object(
    'schemaVersion', 2,
    'experiments', coalesce((select jsonb_agg(
      jsonb_build_object(
        'id',e.id,'title',e.title,'purpose',e.purpose,'environment',e.environment,
        'author',e.author,'published',e.published,'archived',e.archived,
        'version',e.version,'createdAt',e.created_at,'updatedAt',e.updated_at,
        'rows',coalesce((select jsonb_agg(r.payload order by r.row_index)
          from public.npu_results r where r.experiment_id=e.id),'[]'::jsonb)
      ) order by e.updated_at desc,e.id)
      from public.npu_experiments e where p_editor or (e.published and not e.archived)
    ),'[]'::jsonb),
    'presets',case when p_editor then (select payload from public.npu_presets where id=1)
      else '{"model":[],"npu":["FuriosaAI RNGD"],"sdk":[]}'::jsonb end,
    'presetsVersion',case when p_editor then (select version from public.npu_presets where id=1) else 0 end
  );
$$;

-- A save is atomic. Version checks prevent stale editors overwriting newer work.
create or replace function public.npu_apply_changes(
  p_changes jsonb,
  p_presets jsonb default null,
  p_presets_version integer default null
) returns jsonb language plpgsql security invoker set search_path = '' as $$
declare
  change jsonb;
  item jsonb;
  v_experiment_id uuid;
  old_version integer;
  expected integer;
begin
  if jsonb_typeof(p_changes) <> 'array' or jsonb_array_length(p_changes)>100 then
    raise exception 'LAB_INVALID: invalid changes';
  end if;

  -- Lock settings first so all transactions acquire locks in the same order.
  if p_presets is not null then
    select version into old_version from public.npu_presets where id=1 for update;
    if old_version is distinct from p_presets_version then
      raise exception 'LAB_CONFLICT: presets changed';
    end if;
    update public.npu_presets set payload=p_presets,version=version+1 where id=1;
  end if;

  for change in select value from jsonb_array_elements(p_changes) order by value->>'id'
  loop
    v_experiment_id := (change->>'id')::uuid;
    expected := (change->>'expectedVersion')::integer;
    item := change->'experiment';
    if item is null or expected is null or expected < 0 then
      raise exception 'LAB_INVALID: missing version or experiment';
    end if;
    if expected = 0 then
      insert into public.npu_experiments(id,title,purpose,environment,author,published,archived)
      values(v_experiment_id,item->>'title',coalesce(item->>'purpose',''),item->'environment',
        coalesce(item->>'author',''),coalesce((item->>'published')::boolean,false),
        coalesce((item->>'archived')::boolean,false))
      on conflict(id) do nothing;
      if not found then raise exception 'LAB_CONFLICT: experiment already exists'; end if;
    else
      select version into old_version from public.npu_experiments where id=v_experiment_id for update;
      if old_version is distinct from expected then
        raise exception 'LAB_CONFLICT: experiment changed';
      end if;
      update public.npu_experiments set
        title=item->>'title',purpose=coalesce(item->>'purpose',''),environment=item->'environment',
        author=coalesce(item->>'author',''),published=coalesce((item->>'published')::boolean,false),
        archived=coalesce((item->>'archived')::boolean,false),version=version+1,updated_at=now()
      where id=v_experiment_id;
    end if;
    delete from public.npu_results r where r.experiment_id=v_experiment_id;
    insert into public.npu_results(experiment_id,row_index,payload)
      select v_experiment_id, (ordinality-1)::integer, value
      from jsonb_array_elements(item->'rows') with ordinality;
  end loop;
  return public.npu_read_workspace(true);
end;
$$;

revoke all on function public.npu_read_workspace(boolean) from public, anon, authenticated;
revoke all on function public.npu_apply_changes(jsonb,jsonb,integer) from public, anon, authenticated;
grant execute on function public.npu_read_workspace(boolean) to service_role;
grant execute on function public.npu_apply_changes(jsonb,jsonb,integer) to service_role;

commit;

-- Expected: schemaVersion=2, experiments=[], presetsVersion=1.
select public.npu_read_workspace(true);
