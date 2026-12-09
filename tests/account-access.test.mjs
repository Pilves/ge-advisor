import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
globalThis.document = {getElementById: () => null};
const src = await readFile(new URL('../src/ge_advisor/web/static/account-access.js', import.meta.url), 'utf8');
const {folderDigest,accountRequest} = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
const dir = v => ({getFileHandle: async name => {
  assert.equal(name, 'state.json');
  return {getFile:async () => ({text:async () => JSON.stringify({accountHash:v,playerName:'local-only'})})};
}});
test('signed Java identifiers retain full precision; only a digest is transmitted', async () => {
  for (const v of ['9223372036854775807','-9223372036854775808','1234567890123456789']) {
    const digest = await folderDigest(dir(v));
    assert.equal(digest,createHash('sha256').update('ge-advisor/account/v1\0'+v).digest('hex'));
    globalThis.fetch = async (route, opts) => {
      assert.equal(route, '/access/check'); assert.deepEqual(JSON.parse(opts.body),{digest});
      assert.ok(!opts.body.includes(v) && !opts.body.includes('local-only'));
      return {ok:true,json:async()=>({})};
    };
    await accountRequest('check',{digest});
  }
  for (const v of ['-1',null,123,'01','9223372036854775808']) await assert.rejects(folderDigest(dir(v)));
});
test('the account chooser shows the name GE Bridge saved, and only the digest is sent', async () => {
  const {accountSummary, describeAccount} = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
  const now = Date.UTC(2026, 10, 19, 22);
  const state = {rsn: 'Local Only', accountHash: '42', loggedIn: true, timestamp: now - 180000,
                 inventory: {items: {0: {id: 995, quantity: 2_500_000}, 1: {id: 13204, quantity: 10}}}};
  assert.deepEqual(describeAccount(accountSummary(state), '42', now),
                   {title: 'Local Only', detail: 'logged in · 2.51M coins carried · saved 3 min ago'});
  assert.deepEqual(describeAccount(accountSummary({loggedIn: false}), '9876543210', now),
                   {title: 'Account ending 3210', detail: 'logged out · 0 coins carried'});
  globalThis.fetch = async (route, opts) => {
    assert.ok(!opts.body.includes('Local Only') && !opts.body.includes('"42"'));
    return {ok: true, json: async () => ({})};
  };
  await accountRequest('connect', {digest: await folderDigest(dir('42'))});
});
