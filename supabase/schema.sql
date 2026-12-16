-- Flock Finder: tables for spots, hunts and scouts, each row private to its owner.
-- Paste all of this into Supabase: SQL Editor -> New query -> Run. Safe to run again (it skips what already exists).
--
-- Each row holds one spot or log entry exactly as the page stores it (data), keyed by the id the page already
-- uses (local_id), unique per user, so uploading the same entry twice never makes a duplicate.

create or replace function public.ff_touch_updated_at()
returns trigger language plpgsql set search_path = '' as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

create table if not exists public.spots (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null default auth.uid() references auth.users (id) on delete cascade,
  local_id    text not null,
  name        text,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  data        jsonb not null,
  unique (user_id, local_id)
);

create table if not exists public.hunts (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null default auth.uid() references auth.users (id) on delete cascade,
  local_id    text not null,
  date        date,
  spot        text,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  data        jsonb not null,
  unique (user_id, local_id)
);

create table if not exists public.scouts (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null default auth.uid() references auth.users (id) on delete cascade,
  local_id    text not null,
  date        date,
  spot        text,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  data        jsonb not null,
  unique (user_id, local_id)
);

create index if not exists hunts_user_date_idx  on public.hunts  (user_id, date desc);
create index if not exists scouts_user_date_idx on public.scouts (user_id, date desc);
create index if not exists spots_user_name_idx  on public.spots  (user_id, name);

-- Keep updated_at current on every edit
drop trigger if exists spots_touch  on public.spots;
drop trigger if exists hunts_touch  on public.hunts;
drop trigger if exists scouts_touch on public.scouts;
create trigger spots_touch  before update on public.spots  for each row execute function public.ff_touch_updated_at();
create trigger hunts_touch  before update on public.hunts  for each row execute function public.ff_touch_updated_at();
create trigger scouts_touch before update on public.scouts for each row execute function public.ff_touch_updated_at();

-- Row-level security: a signed-in person can only see, add, change or delete their own rows.
-- Signed-out visitors (the public key alone) get nothing.
alter table public.spots  enable row level security;
alter table public.hunts  enable row level security;
alter table public.scouts enable row level security;

do $$
declare t text;
begin
  foreach t in array array['spots', 'hunts', 'scouts'] loop
    execute format('drop policy if exists "own rows: select" on public.%I', t);
    execute format('drop policy if exists "own rows: insert" on public.%I', t);
    execute format('drop policy if exists "own rows: update" on public.%I', t);
    execute format('drop policy if exists "own rows: delete" on public.%I', t);
    execute format('create policy "own rows: select" on public.%I for select to authenticated using (user_id = (select auth.uid()))', t);
    execute format('create policy "own rows: insert" on public.%I for insert to authenticated with check (user_id = (select auth.uid()))', t);
    execute format('create policy "own rows: update" on public.%I for update to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()))', t);
    execute format('create policy "own rows: delete" on public.%I for delete to authenticated using (user_id = (select auth.uid()))', t);
  end loop;
end $$;

-- Signed-in users may use the tables (row-level security above still limits them to their own rows).
revoke all on public.spots, public.hunts, public.scouts from anon;
grant select, insert, update, delete on public.spots, public.hunts, public.scouts to authenticated;
-- The keep-awake check in GitHub Actions reads spots with the public key; it must get an empty answer, not an error.
grant select on public.spots to anon;
