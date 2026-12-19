const { FileRepository } = require('@cubejs-backend/server-core');
const PostgresDriver = require('@cubejs-backend/postgres-driver');
const MySqlDriver = require('@cubejs-backend/mysql-driver');
const fetch = require('node-fetch');

// `data-models/library.js` already reads this same env var expecting the full
// CUBE_CONFIG path (docker-compose sets LIBRARY_URL=http://library:3001/v1/CUBE_CONFIG
// for this exact reason) and derives the VIEW endpoint by replacing the last
// path segment — reuse that derivation here instead of a second env var or a
// different assumed shape for the same name.
const connectionUrl = (dataSource) =>
  (process.env.LIBRARY_URL || 'http://library:3001/v1/CUBE_CONFIG')
    .replace(/\/[^/]+$/, '/CONNECTION') + `/${dataSource}`;

// Shared by dbType and driverFactory so the two can't drift apart on what
// counts as "the static warehouse Postgres" path.
const isDefaultDataSource = (ds) => !ds || ds === 'default';

// Live datasets' connections are fetched from library once per dataSource and
// cached for this process's lifetime — a connection doesn't change while Cube
// is running (publishing a new one restarts the stack today; see the Phase 1
// design doc's "Deferred" list for a live-refresh story, which is out of scope
// here same as it was there).
const _connectionCache = new Map();

async function fetchConnection(dataSource) {
  if (_connectionCache.has(dataSource)) return _connectionCache.get(dataSource);
  const resp = await fetch(connectionUrl(dataSource));
  if (!resp.ok) {
    throw new Error(`library has no connection for dataSource '${dataSource}' (HTTP ${resp.status})`);
  }
  const conn = await resp.json();
  _connectionCache.set(dataSource, conn);
  return conn;
}

function driverFor(conn) {
  const opts = {
    host: conn.host, port: conn.port, database: conn.database,
    user: conn.user, password: conn.password,
  };
  if (conn.db_type === 'mysql') return new MySqlDriver(opts);
  if (conn.db_type === 'postgres') return new PostgresDriver(opts);
  throw new Error(`unsupported db_type '${conn.db_type}' for dataSource connection`);
}

module.exports = {
  dbType: async ({ dataSource } = {}) => {
    if (isDefaultDataSource(dataSource)) return 'postgres';
    return (await fetchConnection(dataSource)).db_type;
  },

  driverFactory: async ({ dataSource } = {}) => {
    if (isDefaultDataSource(dataSource)) {
      return new PostgresDriver({
        host:     process.env.CUBEJS_DB_HOST     || 'postgres',
        port:     parseInt(process.env.CUBEJS_DB_PORT || '5432'),
        database: process.env.CUBEJS_DB_NAME     || 'reporting',
        user:     process.env.CUBEJS_DB_USER     || 'postgres',
        password: process.env.CUBEJS_DB_PASS     || 'postgres',
      });
    }
    return driverFor(await fetchConnection(dataSource));
  },

  checkAuth: () => {},

  queryRewrite: (query) => query,

  repositoryFactory: () =>
    new FileRepository('data-models/dynamic'),

  http: {
    cors: {
      origin: '*',
      credentials: true,
      methods: 'GET,HEAD,PUT,PATCH,POST,DELETE',
      allowedHeaders: ['Content-Type', 'Authorization', 'x-request-id'],
      optionsSuccessStatus: 204,
    },
  },

  logger: (msg, params) => {
    const safe = { ...params };
    delete safe.securityContext;
    console.log(`[cube] ${msg}:`, JSON.stringify(safe));
  },
};
