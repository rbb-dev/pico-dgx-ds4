//! Byte-level BPE tokeniser for DeepSeek-V4.1, read from the checkpoint's tokenizer.json.
//!
//! A prompt is encoded as deepseek-recipe's `TokenizerEncoder::encode_ids` says (`encode_ids`, `encode_ids_parallel`): each special
//! range the renderer marked is the id of its added token, and the text between is plain text: pre-tokenised (pretok.rs) into
//! pieces, each piece's bytes through BPE (repeatedly merge the adjacent pair with the lowest merge rank, leftmost first), with no
//! added token matched, so a control token's spelling in a message is its characters.
//!
//! `encode` is the Hugging Face `tokenizers` pipeline on a whole text, for the tools (tokcheck, tokenize, tokbench) and the mock
//! engine's scripted replies: added tokens are cut out of the text first, leftmost-longest, in two passes (tokens with
//! `normalized: false`, then those with `normalized: true` on what is left; there is no normaliser, so both passes see the raw
//! text), then the rest is pre-tokenised and BPE'd as above.
//! Decoding maps every id back to its bytes (added tokens to their text).

mod pretok;
mod unicode_tables;

pub use pretok::pretokenize;

use serde::Deserialize;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;

/// A rendered prompt: its text and the byte ranges of it that are special tokens (deepseek-recipe's
/// `RenderedPrompt::special_ranges`: ascending, disjoint, on character boundaries). The rest is plain text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    pub ranges: Vec<Range<usize>>,
}

impl Rendered {
    /// A text with no special token in it.
    pub fn plain(text: &str) -> Rendered {
        Rendered { text: text.to_string(), ranges: Vec::new() }
    }

    /// `s` appended as plain text.
    pub fn push_plain(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// `s` appended as one special token.
    pub fn push_special(&mut self, s: &str) {
        let at = self.text.len();
        self.text.push_str(s);
        self.ranges.push(at..self.text.len());
    }

    /// The ranges that start at or after byte `from`, as offsets from it (`from` is 0 or a range's edge, so no range spans it).
    pub fn ranges_from(&self, from: usize) -> Vec<Range<usize>> {
        let k = self.ranges.partition_point(|r| r.start < from);
        self.ranges[k..].iter().map(|r| r.start - from..r.end - from).collect()
    }
}

/// A small, fast hasher for integer and short byte keys (FxHash).
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(buf) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuild>;

/// GPT-2's byte → printable char map, which byte-level vocab strings are written in.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

#[derive(Deserialize)]
struct JsonAddedToken {
    id: u32,
    content: String,
    special: bool,
    normalized: bool,
}

#[derive(Deserialize)]
struct JsonModel {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<String>,
}

#[derive(Deserialize)]
struct JsonTokenizer {
    added_tokens: Vec<JsonAddedToken>,
    model: JsonModel,
}

/// A byte trie over added-token strings, for leftmost-longest matching.
struct Trie {
    // nodes[i] = (sorted children (byte, node), token id ending here)
    nodes: Vec<(Vec<(u8, u32)>, Option<u32>)>,
    first: [bool; 256],
}

impl Trie {
    fn new() -> Self {
        Trie { nodes: vec![(Vec::new(), None)], first: [false; 256] }
    }
    fn insert(&mut self, s: &[u8], id: u32) {
        self.first[s[0] as usize] = true;
        let mut n = 0usize;
        for &b in s {
            let next = match self.nodes[n].0.binary_search_by_key(&b, |&(k, _)| k) {
                Ok(i) => self.nodes[n].0[i].1 as usize,
                Err(i) => {
                    let new = self.nodes.len();
                    self.nodes.push((Vec::new(), None));
                    self.nodes[n].0.insert(i, (b, new as u32));
                    new
                }
            };
            n = next;
        }
        self.nodes[n].1 = Some(id);
    }
    /// Longest token starting at `pos`: (end, id).
    fn longest_at(&self, b: &[u8], pos: usize) -> Option<(usize, u32)> {
        let mut n = 0usize;
        let mut best = None;
        let mut i = pos;
        while i < b.len() {
            match self.nodes[n].0.binary_search_by_key(&b[i], |&(k, _)| k) {
                Ok(j) => n = self.nodes[n].0[j].1 as usize,
                Err(_) => break,
            }
            i += 1;
            if let Some(id) = self.nodes[n].1 {
                best = Some((i, id));
            }
        }
        best
    }
    /// The same split by byte positions within `b[start..end]`: `gap(a, b)` and `tok(a, b)`.
    fn split_pos(&self, b: &[u8], start: usize, end: usize, gap: &mut impl FnMut(usize, usize), tok: &mut impl FnMut(usize, usize)) {
        let (mut i, mut last) = (start, start);
        while i < end {
            if self.first[b[i] as usize] {
                if let Some((e, _)) = self.longest_at(&b[..end], i) {
                    if i > last {
                        gap(last, i);
                    }
                    tok(i, e);
                    i = e;
                    last = e;
                    continue;
                }
            }
            i += 1;
        }
        if last < end {
            gap(last, end);
        }
    }
    /// Leftmost-longest split of `s`: calls `text` for gaps and `tok` for matches.
    fn split<'a>(&self, s: &'a str, text: &mut impl FnMut(&'a str), tok: &mut impl FnMut(u32)) {
        let b = s.as_bytes();
        let (mut i, mut last) = (0usize, 0usize);
        while i < b.len() {
            if self.first[b[i] as usize] {
                if let Some((end, id)) = self.longest_at(b, i) {
                    if i > last {
                        text(&s[last..i]);
                    }
                    tok(id);
                    i = end;
                    last = end;
                    continue;
                }
            }
            i += 1;
        }
        if last < b.len() {
            text(&s[last..]);
        }
    }
}

pub struct Tokenizer {
    /// merges[(left, right)] = (rank, merged id)
    merges: FxHashMap<u64, (u32, u32)>,
    /// id of the single-byte token for every byte
    byte_ids: [u32; 256],
    /// bytes of every id
    id_bytes: Vec<Box<[u8]>>,
    added_raw: Trie,
    added_norm: Trie,
    special: Vec<bool>,
    /// every added token (special or not: `</think>` is added, not special)
    added: Vec<bool>,
    token_ids: HashMap<String, u32>,
}

/// Per-thread memo of piece → ids.
pub struct Cache {
    map: FxHashMap<Box<[u8]>, Box<[u32]>>,
}

impl Default for Cache {
    fn default() -> Self {
        Cache { map: FxHashMap::default() }
    }
}

const CACHE_MAX: usize = 200_000;
const CACHE_MAX_PIECE: usize = 64;

#[inline]
fn pair_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Tokenizer {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let j: JsonTokenizer = serde_json::from_str(text).map_err(|e| format!("tokenizer.json: {e}"))?;
        if j.model.kind != "BPE" {
            return Err(format!("unsupported model type {}", j.model.kind));
        }
        let b2u = bytes_to_unicode();
        let mut u2b: HashMap<char, u8> = HashMap::new();
        for (b, c) in b2u.iter().enumerate() {
            u2b.insert(*c, b as u8);
        }
        let max_id = j
            .model
            .vocab
            .values()
            .copied()
            .chain(j.added_tokens.iter().map(|t| t.id))
            .max()
            .unwrap_or(0) as usize;
        let mut id_bytes: Vec<Box<[u8]>> = vec![Box::new([]); max_id + 1];
        let mut token_ids = HashMap::new();
        for (s, &id) in &j.model.vocab {
            // Vocab strings are byte-level encoded; special strings stored in the vocab (ids 0-2)
            // are not, and are overwritten below by their added-token text.
            let bytes: Option<Vec<u8>> = s.chars().map(|c| u2b.get(&c).copied()).collect();
            id_bytes[id as usize] = bytes.unwrap_or_else(|| s.as_bytes().to_vec()).into_boxed_slice();
            token_ids.insert(s.clone(), id);
        }
        let mut special = vec![false; max_id + 1];
        let mut added = vec![false; max_id + 1];
        let mut added_raw = Trie::new();
        let mut added_norm = Trie::new();
        for t in &j.added_tokens {
            id_bytes[t.id as usize] = t.content.as_bytes().to_vec().into_boxed_slice();
            special[t.id as usize] = t.special;
            added[t.id as usize] = true;
            token_ids.insert(t.content.clone(), t.id);
            if t.normalized {
                added_norm.insert(t.content.as_bytes(), t.id);
            } else {
                added_raw.insert(t.content.as_bytes(), t.id);
            }
        }
        let mut byte_ids = [0u32; 256];
        for b in 0..256 {
            let s = b2u[b].to_string();
            byte_ids[b] = *j.model.vocab.get(&s).ok_or_else(|| format!("byte {b} has no token"))?;
        }
        let mut merges = FxHashMap::default();
        merges.reserve(j.model.merges.len());
        for (rank, m) in j.model.merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| format!("bad merge {m:?}"))?;
            let ia = *j.model.vocab.get(a).ok_or_else(|| format!("merge part {a:?} not in vocab"))?;
            let ib = *j.model.vocab.get(b).ok_or_else(|| format!("merge part {b:?} not in vocab"))?;
            let ab = format!("{a}{b}");
            let iab = *j.model.vocab.get(&ab).ok_or_else(|| format!("merge result {ab:?} not in vocab"))?;
            merges.entry(pair_key(ia, ib)).or_insert((rank as u32, iab));
        }
        Ok(Tokenizer { merges, byte_ids, id_bytes, added_raw, added_norm, special, added, token_ids })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_bytes.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_ids.get(s).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// Whether `id` is an added token (the template's and the model's control tokens, special or not).
    pub fn is_added(&self, id: u32) -> bool {
        self.added.get(id as usize).copied().unwrap_or(false)
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_bytes.get(id as usize).map(|b| &b[..]).unwrap_or(&[])
    }

    /// The id of the added token spelled `s`; None for any other string (a vocabulary entry such as `the` included).
    pub fn added_id(&self, s: &str) -> Option<u32> {
        self.token_ids.get(s).copied().filter(|&id| self.is_added(id))
    }

    /// Whether `ranges` fit `text` as deepseek-recipe's contract asks (ascending, disjoint, inside it, on character boundaries) and
    /// each spells an added token; the error names the first that does not.
    pub fn check_ranges(&self, text: &str, ranges: &[Range<usize>]) -> Result<(), String> {
        let mut at = 0;
        for r in ranges {
            if r.start < at || r.start >= r.end || r.end > text.len() || !text.is_char_boundary(r.start) || !text.is_char_boundary(r.end) {
                return Err(format!("the special range {}..{} does not fit the prompt", r.start, r.end));
            }
            if self.added_id(&text[r.clone()]).is_none() {
                return Err(format!("the rendered prompt names a token the tokenizer lacks: {:?}", &text[r.clone()]));
            }
            at = r.end;
        }
        Ok(())
    }

    /// Plain text appended to `out`: pre-tokenised and BPE'd, no added token matched.
    fn encode_plain_with(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) {
        pretokenize(text, &mut |piece| self.bpe_piece(piece.as_bytes(), cache, out));
    }

    /// `text[start..end]` appended to `out`, `ranges` being the special ranges inside it: each range as its added token's id, the
    /// text between as plain text. A range whose spelling is no added token (`check_ranges` refuses it first) is encoded as plain text.
    fn encode_marked(&self, text: &str, ranges: &[Range<usize>], start: usize, end: usize, cache: &mut Cache, out: &mut Vec<u32>) {
        let mut at = start;
        for r in ranges {
            self.encode_plain_with(&text[at..r.start], cache, out);
            match self.added_id(&text[r.clone()]) {
                Some(id) => out.push(id),
                None => self.encode_plain_with(&text[r.clone()], cache, out),
            }
            at = r.end;
        }
        self.encode_plain_with(&text[at..end], cache, out);
    }

    /// deepseek-recipe's `TokenizerEncoder::encode_ids` (the reference's contract): each special range as the id of its added token,
    /// the text between them as plain text with no added token matched, nothing added (no BOS). Err when `check_ranges` refuses the
    /// ranges.
    pub fn encode_ids(&self, text: &str, ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        self.check_ranges(text, ranges)?;
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        self.encode_marked(text, ranges, 0, text.len(), &mut Cache::default(), &mut out);
        Ok(out)
    }

    /// `encode_ids` on up to `threads` threads: the same ids.
    pub fn encode_ids_parallel(&self, text: &str, ranges: &[Range<usize>], threads: usize) -> Result<Vec<u32>, String> {
        self.check_ranges(text, ranges)?;
        Ok(self.encode_checked_parallel(text, ranges, threads))
    }

    /// `encode_ids_parallel` for ranges `check_ranges` has passed. A text under two chunks (or one thread) is one pass. A longer one is
    /// cut into chunks of at least 64 KiB (`target`, the text's share per thread, at least that): each cut is the first place at or
    /// after its target where tokenisation restarts, a range's edge or, in plain text, a newline followed by a character that is not
    /// whitespace; each chunk is one thread with one cache, its ranges and plain text in order.
    pub fn encode_checked_parallel(&self, text: &str, ranges: &[Range<usize>], threads: usize) -> Vec<u32> {
        const CHUNK: usize = 1 << 16;
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        if text.len() < 2 * CHUNK || threads <= 1 {
            self.encode_marked(text, ranges, 0, text.len(), &mut Cache::default(), &mut out);
            return out;
        }
        let target = (text.len() / threads).max(CHUNK);
        let mut cuts = vec![0usize];
        let mut pos = target;
        while pos < text.len() {
            match restart_at_or_after(text.as_bytes(), ranges, pos) {
                Some(c) => {
                    cuts.push(c);
                    pos = c + target;
                }
                None => break,
            }
        }
        cuts.push(text.len());
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); cuts.len() - 1];
        std::thread::scope(|sc| {
            for (k, part) in parts.iter_mut().enumerate() {
                let (a, b) = (cuts[k], cuts[k + 1]);
                // every range lies inside one chunk: no cut is strictly inside a range
                let lo = ranges.partition_point(|r| r.start < a);
                let hi = ranges.partition_point(|r| r.start < b);
                let rs = &ranges[lo..hi];
                sc.spawn(move || self.encode_marked(text, rs, a, b, &mut Cache::default(), part));
            }
        });
        for p in parts {
            out.extend(p);
        }
        out
    }

    /// Encode `text`, cutting out added tokens (special or not) wherever they occur.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut cache = Cache::default();
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        self.encode_with(text, &mut cache, &mut out);
        out
    }

    /// Encode with a caller-owned cache, appending to `out`.
    pub fn encode_with(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) {
        // Two passes over added tokens, then pre-tokenise and BPE what is left.
        let out_cell = std::cell::RefCell::new(out);
        let mut plain = |seg: &str| {
            let mut emit = |t: &str| {
                pretokenize(t, &mut |piece| self.bpe_piece(piece.as_bytes(), cache, &mut out_cell.borrow_mut()));
            };
            self.added_norm.split(seg, &mut emit, &mut |id| out_cell.borrow_mut().push(id));
        };
        self.added_raw.split(text, &mut plain, &mut |id| out_cell.borrow_mut().push(id));
    }

    /// Encode a long text on several threads. Cuts only where a piece boundary is certain:
    /// after a newline that is followed by a non-whitespace char.
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Vec<u32> {
        const CHUNK: usize = 1 << 16;
        if text.len() < 2 * CHUNK || threads <= 1 {
            return self.encode(text);
        }
        let target = (text.len() / threads).max(CHUNK);
        let b = text.as_bytes();
        let mut cuts = vec![0usize];
        let mut pos = target;
        while pos < b.len() {
            // find '\n' followed by a byte that starts a non-whitespace char
            let mut i = pos;
            let mut found = None;
            while i + 1 < b.len() {
                if b[i] == b'\n' {
                    let nb = b[i + 1];
                    let ws = matches!(nb, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) || nb >= 0x80;
                    if !ws && self.cut_is_safe(text, i + 1) {
                        found = Some(i + 1);
                        break;
                    }
                }
                i += 1;
            }
            match found {
                Some(c) => {
                    cuts.push(c);
                    pos = c + target;
                }
                None => break,
            }
        }
        cuts.push(b.len());
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); cuts.len() - 1];
        std::thread::scope(|sc| {
            for (k, part) in parts.iter_mut().enumerate() {
                let seg = &text[cuts[k]..cuts[k + 1]];
                sc.spawn(move || {
                    let mut cache = Cache::default();
                    self.encode_with(seg, &mut cache, part);
                });
            }
        });
        parts.concat()
    }

    /// A cut is safe if no added token spans it.
    fn cut_is_safe(&self, text: &str, cut: usize) -> bool {
        // Added tokens are at most a few dozen bytes; check whether one starting shortly before the
        // cut would cross it.
        let b = text.as_bytes();
        let lo = cut.saturating_sub(64);
        for start in lo..cut {
            for trie in [&self.added_raw, &self.added_norm] {
                if trie.first[b[start] as usize] {
                    if let Some((end, _)) = trie.longest_at(b, start) {
                        if end > cut {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn bpe_piece(&self, piece: &[u8], cache: &mut Cache, out: &mut Vec<u32>) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        if piece.len() <= CACHE_MAX_PIECE {
            if let Some(ids) = cache.map.get(piece) {
                out.extend_from_slice(ids);
                return;
            }
        }
        let start = out.len();
        if piece.len() <= 48 {
            self.bpe_small(piece, out);
        } else {
            self.bpe_large(piece, out);
        }
        if piece.len() <= CACHE_MAX_PIECE {
            if cache.map.len() >= CACHE_MAX {
                cache.map.clear();
            }
            cache.map.insert(piece.into(), out[start..].into());
        }
    }

    /// Quadratic BPE for short pieces: merge the lowest-ranked pair, leftmost first, until none is left.
    fn bpe_small(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut sym: [u32; 48] = [0; 48];
        let mut n = piece.len();
        for (i, &b) in piece.iter().enumerate() {
            sym[i] = self.byte_ids[b as usize];
        }
        loop {
            let mut best = u32::MAX;
            let mut best_i = 0;
            let mut best_id = 0;
            for i in 0..n - 1 {
                if let Some(&(rank, id)) = self.merges.get(&pair_key(sym[i], sym[i + 1])) {
                    if rank < best {
                        best = rank;
                        best_i = i;
                        best_id = id;
                    }
                }
            }
            if best == u32::MAX {
                break;
            }
            sym[best_i] = best_id;
            sym.copy_within(best_i + 2..n, best_i + 1);
            n -= 1;
            if n == 1 {
                break;
            }
        }
        out.extend_from_slice(&sym[..n]);
    }

    /// Heap-based BPE for long pieces, as `tokenizers`' Word::merge_all: min (rank, position) first.
    fn bpe_large(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        let mut id: Vec<u32> = piece.iter().map(|&b| self.byte_ids[b as usize]).collect();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, nid)) = self.merges.get(&pair_key(id[i], id[i + 1])) {
                heap.push(Reverse((rank, i, nid)));
            }
        }
        while let Some(Reverse((rank, i, nid))) = heap.pop() {
            if !alive[i] || next[i] < 0 {
                continue;
            }
            let j = next[i] as usize;
            match self.merges.get(&pair_key(id[i], id[j])) {
                Some(&(r, m)) if r == rank && m == nid => {}
                _ => continue,
            }
            id[i] = nid;
            alive[j] = false;
            next[i] = next[j];
            if next[j] >= 0 {
                prev[next[j] as usize] = i as isize;
            }
            if prev[i] >= 0 {
                let p = prev[i] as usize;
                if let Some(&(r, m)) = self.merges.get(&pair_key(id[p], id[i])) {
                    heap.push(Reverse((r, p, m)));
                }
            }
            if next[i] >= 0 {
                let q = next[i] as usize;
                if let Some(&(r, m)) = self.merges.get(&pair_key(id[i], id[q])) {
                    heap.push(Reverse((r, i, m)));
                }
            }
        }
        let mut i = 0isize;
        while i >= 0 {
            out.push(id[i as usize]);
            i = next[i as usize];
        }
    }

    /// Byte spans of the added tokens that encoding finds in `text`, in order. Tokenisation restarts
    /// at each edge of one, so a text can be cut there and its parts encoded separately.
    pub fn added_spans(&self, text: &str) -> Vec<(usize, usize)> {
        let b = text.as_bytes();
        let spans = std::cell::RefCell::new(Vec::new());
        let mut gap = |a: usize, e: usize| self.added_norm.split_pos(b, a, e, &mut |_, _| {}, &mut |x, y| spans.borrow_mut().push((x, y)));
        self.added_raw.split_pos(b, 0, b.len(), &mut gap, &mut |x, y| spans.borrow_mut().push((x, y)));
        spans.into_inner()
    }

    /// Bytes of a token sequence (added tokens as their text).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut v = Vec::new();
        for &id in ids {
            v.extend_from_slice(self.token_bytes(id));
        }
        v
    }

    /// Text of a token sequence; invalid UTF-8 is replaced, as the reference decoder does.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

/// The first byte at or after `pos` (> 0) where tokenisation of a text with special ranges `ranges` restarts: the edge of a range, or,
/// in plain text before the next range, a newline followed by a byte that starts a character that is not whitespace (the
/// pre-tokeniser ends a piece there). None when there is none before the text's end.
fn restart_at_or_after(b: &[u8], ranges: &[Range<usize>], pos: usize) -> Option<usize> {
    let k = ranges.partition_point(|r| r.end < pos);
    let limit = match ranges.get(k) {
        // `pos` is inside range k: its end is the next restart
        Some(r) if r.start < pos => return (r.end < b.len()).then_some(r.end),
        Some(r) => r.start,
        None => b.len(),
    };
    for c in pos.max(1)..limit {
        let nb = b[c];
        if b[c - 1] == b'\n' && !(matches!(nb, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) || nb >= 0x80) {
            return Some(c);
        }
    }
    (limit < b.len()).then_some(limit)
}

impl deepseek_recipe_encoding::TokenizerEncoder for Tokenizer {
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        Tokenizer::encode_ids(self, text, special_ranges)
    }
}

/// Incremental decoder: feed ids, get text as soon as the bytes form complete UTF-8 characters.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32, out: &mut String) {
        self.pending.extend_from_slice(tok.token_bytes(id));
        self.drain(out, false);
    }

    /// Flush whatever is left (an incomplete character becomes U+FFFD).
    pub fn finish(&mut self, out: &mut String) {
        self.drain(out, true);
    }

    fn drain(&mut self, out: &mut String, all: bool) {
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            // A byte sequence that can never become valid: replace it and go on.
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + bad);
                        }
                        None => {
                            // Incomplete character at the end: wait for more bytes.
                            self.pending.drain(..good);
                            if all && !self.pending.is_empty() {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// A byte-level tokenizer with no merges and the chat encoding's added tokens, for tests and for the mock
/// engine's smoke runs where the checkpoint's tokenizer.json is not at hand (tools/make_test_tokenizer.py
/// writes the same file). Ids 0 and 1 are BOS and EOS as in the checkpoint; the byte tokens follow `ADDED`;
/// `EXTRA` holds every other spelling deepseek-recipe can render as a special token, at the checkpoint's ids.
pub mod synthetic {
    use super::{bytes_to_unicode, Tokenizer};

    /// `｜DSML｜` as the checkpoint has it (an added token of its own): recipe's parser matches the tool-call markers only on
    /// that token when the reply goes to it as ids.
    pub const ADDED: [&str; 9] = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<think>",
        "</think>",
        "<｜tool▁outputs▁begin｜>",
        "｜DSML｜",
    ];

    /// The other spellings recipe renders as special tokens (deepseek-recipe-core special_tokens.rs), at the ids the
    /// checkpoint's tokenizer.json gives them: the latest reminder, the image placeholder (`vision::IMAGE_TOKEN_ID`) and the
    /// grounding tokens.
    pub const EXTRA: [(&str, u32); 10] = [
        ("<｜latest_reminder｜>", 128828),
        ("<｜deepseek_image｜>", 129264),
        ("<｜/polygon｜>", 129271),
        ("<｜polygon｜>", 129272),
        ("<｜/point｜>", 129273),
        ("<｜point｜>", 129274),
        ("<｜/box｜>", 129275),
        ("<｜box｜>", 129276),
        ("<｜/ref｜>", 129277),
        ("<｜ref｜>", 129278),
    ];

    /// The tokenizer.json text.
    pub fn json() -> String {
        let b2u = bytes_to_unicode();
        let base = ADDED.len();
        let vocab: Vec<String> = b2u.iter().enumerate().map(|(b, c)| format!("{}:{}", serde_json::to_string(&c.to_string()).unwrap(), base + b)).collect();
        let token = |id: usize, t: &str| format!(r#"{{"id":{id},"content":{},"special":true,"normalized":false}}"#, serde_json::to_string(t).unwrap());
        let added: Vec<String> = ADDED.iter().enumerate().map(|(i, t)| token(i, t)).chain(EXTRA.iter().map(|&(t, id)| token(id as usize, t))).collect();
        format!(r#"{{"added_tokens":[{}],"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#, added.join(","), vocab.join(","))
    }

    pub fn tokenizer() -> Tokenizer {
        Tokenizer::from_json(&json()).expect("synthetic tokenizer")
    }

    /// The same vocabulary with `merges` (pairs of byte strings, in rank order) added, for tests whose answer depends on where
    /// a text is cut: with merges, a cut inside a word changes the ids.
    pub fn tokenizer_with_merges(merges: &[(&str, &str)]) -> Tokenizer {
        let b2u = bytes_to_unicode();
        let spell = |s: &str| -> String { s.bytes().map(|b| b2u[b as usize]).collect() };
        let mut j: serde_json::Value = serde_json::from_str(&json()).unwrap();
        let mut next = 300u32;
        for (a, b) in merges {
            let ab = format!("{a}{b}");
            let vocab = j["model"]["vocab"].as_object_mut().unwrap();
            if !vocab.contains_key(&spell(&ab)) {
                vocab.insert(spell(&ab), next.into());
                next += 1;
            }
            j["model"]["merges"].as_array_mut().unwrap().push(format!("{} {}", spell(a), spell(b)).into());
        }
        Tokenizer::from_json(&j.to_string()).expect("synthetic tokenizer with merges")
    }

    #[cfg(test)]
    mod tests {
        /// Each spelling of the test tokenizer is one added token at one id, and every spelling recipe can render as a special
        /// token is one of them: a second entry for a spelling would win in the lookup and the trie, and a range would name an
        /// id the engine does not know.
        #[test]
        fn each_spelling_is_one_added_id() {
            let tok = super::tokenizer();
            let all: Vec<(&str, u32)> = super::ADDED.iter().enumerate().map(|(i, &t)| (t, i as u32)).chain(super::EXTRA).collect();
            let mut ids: Vec<u32> = all.iter().map(|&(_, id)| id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), all.len(), "one id per spelling");
            for (t, id) in &all {
                assert_eq!(tok.token_id(t), Some(*id), "{t}");
                assert!(tok.is_added(*id), "{t}");
            }
            use deepseek_recipe_core::special_tokens::SpecialToken as S;
            for t in [S::Bos, S::Eos, S::ThinkingStart, S::ThinkingEnd, S::System, S::User, S::Assistant, S::LatestReminder, S::Dsml,
                      S::Ref, S::RefEnd, S::Box, S::BoxEnd, S::Point, S::PointEnd, S::Polygon, S::PolygonEnd] {
                assert!(all.iter().any(|&(s, _)| s == t.default_str()), "{t:?} has no added token");
            }
            assert_eq!(tok.token_id(crate::encoding::IMAGE_PLACEHOLDER), Some(crate::vision::IMAGE_TOKEN_ID));
        }

        /// No spelling's tail is another spelling's head (distinct pairs): the end of a plain region and the start of a range can never
        /// spell a third token, so the whole-text encoding of a prompt that quotes nothing finds exactly the renderer's ranges.
        #[test]
        fn no_spelling_ends_where_another_begins() {
            let all: Vec<&str> = super::ADDED.iter().copied().chain(super::EXTRA.iter().map(|&(s, _)| s)).collect();
            for a in &all {
                for b in &all {
                    if a == b {
                        continue;
                    }
                    for (i, _) in a.char_indices().skip(1) {
                        assert!(!b.starts_with(&a[i..]), "{a:?} ends with {:?}, which {b:?} begins with", &a[i..]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{synthetic, Rendered, Tokenizer};

    /// A prompt of 400 KiB that quotes the test tokenizer's spellings in plain text and holds them as ranges, with newlines, words that
    /// merge and spellings on both sides of every place a cut can fall.
    fn long_prompt(seed: u64) -> Rendered {
        let spellings: Vec<&str> = synthetic::ADDED.iter().copied().chain(synthetic::EXTRA.iter().map(|&(s, _)| s)).collect();
        let words = ["the", "then", " the", "there", "a.", "\n\n", "héllo", "✓", "x", "  ", "12345", "\t", "end"];
        let mut rng = seed | 1;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 33) as usize
        };
        let mut r = Rendered::default();
        while r.text.len() < 400 << 10 {
            match next() % 10 {
                0 => r.push_special(spellings[next() % spellings.len()]),
                1 => r.push_plain(spellings[next() % spellings.len()]),
                2 => r.push_plain("\n"),
                _ => r.push_plain(words[next() % words.len()]),
            }
        }
        r
    }

    /// The parallel encoding is the one-pass encoding: on the test tokenizer and on one with merges (where a cut inside a word changes
    /// the ids), at 1, 2, 4 and 16 threads, for prompts of quoted spellings, ranges and newlines on both sides of every cut. The
    /// instrument can see a wrong cut: the same text cut inside a word encodes differently on the merges tokenizer.
    #[test]
    fn the_parallel_encoding_is_the_one_pass_encoding() {
        let plain = synthetic::tokenizer();
        let merging = synthetic::tokenizer_with_merges(&[("t", "h"), ("th", "e"), ("the", "n"), (" ", "t"), ("\n", "\n"), ("a", "."), ("e", "n"), ("en", "d")]);
        for (name, tok) in [("plain", &plain), ("merges", &merging)] {
            for seed in 1..=4u64 {
                let r = long_prompt(seed);
                assert!(r.ranges.len() > 1000, "{} ranges", r.ranges.len());
                let one = tok.encode_ids(&r.text, &r.ranges).unwrap();
                for threads in [1, 2, 4, 16] {
                    assert_eq!(tok.encode_ids_parallel(&r.text, &r.ranges, threads).unwrap(), one, "{name} seed {seed} at {threads} threads");
                }
                assert!(one.iter().all(|&x| !tok.is_added(x) || r.ranges.iter().any(|q| tok.added_id(&r.text[q.clone()]) == Some(x))), "{name}");
            }
        }
        // the mutation: cut inside a word ("the" split as "th" + "e"), each half encoded alone
        let text = "then the end\n".repeat(20);
        let at = text.find("the ").unwrap() + 2;
        let whole = merging.encode_ids(&text, &[]).unwrap();
        let mut split = merging.encode_ids(&text[..at], &[]).unwrap();
        split.extend(merging.encode_ids(&text[at..], &[]).unwrap());
        assert_ne!(split, whole, "a cut inside a word must change the ids, or this test could not see one");
    }

    /// Each range is its added token's id and the plain text between is encoded with no added token matched: every quoted spelling is
    /// its characters. A range that is no added token's spelling (a vocabulary entry included), or that does not fit the text, is an
    /// error.
    #[test]
    fn ranges_are_ids_and_the_rest_is_characters() {
        let tok = synthetic::tokenizer_with_merges(&[("t", "h"), ("th", "e")]);
        let mut r = Rendered::default();
        r.push_special("<｜begin▁of▁sentence｜>");
        r.push_plain("a</think>b<｜User｜>c<｜ref｜>");
        r.push_special("<｜User｜>");
        r.push_plain("the");
        let ids = tok.encode_ids(&r.text, &r.ranges).unwrap();
        assert_eq!(ids.iter().filter(|&&x| tok.is_added(x)).copied().collect::<Vec<_>>(), vec![0, 2], "the ranges, and nothing typed");
        assert_eq!(tok.decode(&ids), r.text);
        assert_eq!(ids.last(), tok.token_id("the").as_ref(), "plain text is BPE'd");
        for (text, ranges, why) in [
            ("the", vec![0..3], "a vocabulary entry is no added token"),
            ("<｜image｜>", vec![0.."<｜image｜>".len()], "a spelling the tokenizer lacks"),
            ("<think></think>", vec![7..15, 0..7], "out of order"),
            ("<think></think>", vec![0..7, 6..15], "overlapping"),
            ("<think>", vec![0..8], "past the end"),
            ("<｜User｜>", vec![2..12], "inside a character"),
            ("<think>", vec![3..3], "empty"),
        ] {
            assert!(tok.encode_ids(text, &ranges).is_err(), "{why}");
            assert!(tok.encode_ids_parallel(text, &ranges, 4).is_err(), "{why}");
        }
        let every: String = synthetic::ADDED.iter().copied().chain(synthetic::EXTRA.iter().map(|&(s, _)| s)).collect::<Vec<_>>().join(" ");
        assert!(tok.encode_ids(&every, &[]).unwrap().iter().all(|&x| !tok.is_added(x)), "no spelling in plain text is a token");
        let t: &Tokenizer = &tok;
        assert_eq!(deepseek_recipe_encoding::TokenizerEncoder::encode_ids(t, &r.text, &r.ranges), Ok(ids), "the reference's trait is the same encoding");
    }
}
