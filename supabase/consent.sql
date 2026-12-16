-- Flock Finder: data-use agreement. Paste all of this into Supabase > SQL Editor > New query and click Run.
-- Safe to run more than once. Run it after schema.sql.

-- 1. One row per account and agreement: when they agreed, and the exact wording they agreed to.
create table if not exists public.consents (
  user_id    uuid not null default auth.uid() references auth.users (id) on delete cascade,
  kind       text not null default 'data_use',
  version    text not null,
  text       text not null,
  agreed_at  timestamptz not null default now(),
  primary key (user_id, kind)
);

-- 2. Row-level security: each person can read and add only their own agreement. No updates or deletes,
--    so the record of what was agreed and when stays as it was.
alter table public.consents enable row level security;
drop policy if exists "own consent: select" on public.consents;
drop policy if exists "own consent: insert" on public.consents;
create policy "own consent: select" on public.consents for select to authenticated using (user_id = (select auth.uid()));
create policy "own consent: insert" on public.consents for insert to authenticated with check (user_id = (select auth.uid()));
revoke all on public.consents from anon;
grant select, insert on public.consents to authenticated;

-- 3. Until someone has agreed, the database refuses to save their hunts, scouts and spots
--    (adding or changing rows needs an agreement on file). Reading and deleting their own rows still work.
do $$
declare t text;
begin
  foreach t in array array['spots', 'hunts', 'scouts'] loop
    execute format('drop policy if exists "own rows: insert" on public.%I', t);
    execute format('drop policy if exists "own rows: update" on public.%I', t);
    execute format('create policy "own rows: insert" on public.%I for insert to authenticated with check ('
      || 'user_id = (select auth.uid()) and exists (select 1 from public.consents c where c.user_id = (select auth.uid()) and c.kind = ''data_use''))', t);
    execute format('create policy "own rows: update" on public.%I for update to authenticated using (user_id = (select auth.uid())) with check ('
      || 'user_id = (select auth.uid()) and exists (select 1 from public.consents c where c.user_id = (select auth.uid()) and c.kind = ''data_use''))', t);
  end loop;
end $$;
