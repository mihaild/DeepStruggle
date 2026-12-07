// Bundled by tests/web/test_sha256.py: the page's own SHA-256 (web/ui/src/game/sha256.ts), the digest a record
// names a model by where the browser has no crypto.subtle (plain http on a LAN address).
//   node sha256.mjs <file> ...
// For each file: the page's own digest, and sha256Hex's answer with crypto.subtle taken away (the fallback a page
// on plain http takes) and with it (node has one). Then the standard's vectors, as text.
import { readFileSync } from "node:fs";
import { sha256Hex, sha256HexSync } from "../../../web/ui/src/game/sha256";

const files = process.argv.slice(2);
const own = files.map(f => sha256HexSync(new Uint8Array(readFileSync(f))));
const withSubtle = await Promise.all(files.map(f => sha256Hex(new Uint8Array(readFileSync(f)))));

// A page on plain http: no crypto.subtle at all.
const saved = Object.getOwnPropertyDescriptor(globalThis, "crypto");
Object.defineProperty(globalThis, "crypto", { value: undefined, configurable: true, writable: true });
const noSubtle = typeof crypto === "undefined" || !crypto?.subtle;
const fallback = await Promise.all(files.map(f => sha256Hex(new Uint8Array(readFileSync(f)))));
const fallbackText = await sha256Hex("abc");
if (saved) Object.defineProperty(globalThis, "crypto", saved);

const vectors: Record<string, string> = {};
for (const text of ["", "abc", "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", "a".repeat(1_000_000)]) {
  vectors[text.length > 64 ? `a*${text.length}` : text] = sha256HexSync(text);
}
console.log(JSON.stringify({ own, with_subtle: withSubtle, no_subtle: noSubtle, fallback, fallback_text: fallbackText, vectors }));
