-- Run this ONCE in Supabase: Dashboard -> SQL Editor -> New query -> paste -> Run

create table if not exists public.analyses (
  id             text primary key,
  created_at     timestamptz not null default now(),
  kind           text not null check (kind in ('image', 'video')),
  filename       text,
  frames         integer,
  max_objects    integer,
  max_faces      integer,
  avg_motion_pct real,
  classes        jsonb default '{}'::jsonb,
  ocr_text       text,
  video_url      text,
  report_url     text,
  dashboard_url  text,
  snapshot_urls  jsonb default '[]'::jsonb,
  stored_files   jsonb default '[]'::jsonb
);

create table if not exists public.frame_stats (
  id          bigint generated always as identity primary key,
  analysis_id text not null references public.analyses(id) on delete cascade,
  frame       integer not null,
  objects     integer,
  faces       integer,
  motion      real,
  flow        real
);
create index if not exists frame_stats_analysis_idx on public.frame_stats(analysis_id);

-- Lock the tables: only the server (service/secret key) can read or write them.
alter table public.analyses    enable row level security;
alter table public.frame_stats enable row level security;

-- Public storage bucket for result videos / images
insert into storage.buckets (id, name, public)
values ('results', 'results', true)
on conflict (id) do nothing;
