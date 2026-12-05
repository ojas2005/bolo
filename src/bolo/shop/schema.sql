create extension if not exists pg_trgm;

create table if not exists products (
    id serial primary key,
    name text not null,
    brand text,
    category text not null,
    size text not null,
    price_paise integer not null check (price_paise > 0),
    in_stock boolean not null default true,
    aliases text[] not null default '{}',
    -- lowercased name, brand and aliases, filled on insert; what fuzzy search matches against
    search_terms text not null default ''
);

-- GiST (not GIN) so search can order by the <<-> distance operator straight from the index.
create index if not exists products_search_trgm on products using gist (search_terms gist_trgm_ops);

create table if not exists customers (
    id serial primary key,
    phone text not null unique,
    name text,
    address text
);

create table if not exists orders (
    id integer generated always as identity (start with 1001) primary key,
    customer_id integer not null references customers,
    status text not null default 'confirmed'
        check (status in ('confirmed', 'packed', 'delivered', 'cancelled')),
    fulfilment text not null check (fulfilment in ('delivery', 'pickup')),
    payment text not null check (payment in ('cash', 'upi')),
    total_paise integer not null,
    created_at timestamptz not null default now()
);

create table if not exists order_items (
    order_id integer not null references orders on delete cascade,
    product_id integer not null references products,
    qty integer not null check (qty > 0),
    price_paise integer not null,
    primary key (order_id, product_id)
);

-- One row per caller turn; marks are ms since the caller stopped speaking (BL-04).
create table if not exists turn_traces (
    id bigserial primary key,
    call_id text not null,
    turn_no integer not null,
    interrupted boolean not null default false,
    marks jsonb not null,
    created_at timestamptz not null default now()
);

create index if not exists turn_traces_created_at on turn_traces (created_at desc);

-- One row per call (BL-31). The transcript is personal data: the retention job deletes
-- rows 30 days after the call started.
create table if not exists calls (
    id text primary key,
    started_at timestamptz not null,
    ended_at timestamptz not null,
    notice_played boolean not null,
    order_id integer references orders on delete set null,
    transcript jsonb not null
);

create index if not exists calls_started_at on calls (started_at);

-- Also applies to shops whose orders table already exists.
alter table orders add column if not exists ref varchar(64);
create unique index if not exists orders_ref on orders (ref);

create table if not exists messages (
    id bigserial primary key,
    call_id varchar(64) not null,
    phone varchar(32) not null,
    text varchar(500) not null check (length(trim(text)) > 0),
    reason text not null check (reason in ('caller', 'agent_failure')),
    created_at timestamptz not null default now(),
    handled boolean not null default false
);
create index if not exists messages_created_at on messages (created_at);
