//! Zero-dependency ASCII-case-insensitive Byte Aho-Corasick Automaton (`EntityScopeMatcher`)
//! for `O(W)` multi-entity rolling-window tracking and nearest-subject scope resolution.

use std::collections::VecDeque;

use crate::shard::FactSpan;

#[derive(Debug, Clone)]
struct AcNode {
    next: Vec<(u8, u32)>,
    fail: u32,
    /// `(entity_byte_len, span_id)` outputs terminating at this state.
    outputs: Vec<(u16, u32)>,
}

impl AcNode {
    fn new() -> Self {
        Self {
            next: Vec::new(),
            fail: 0,
            outputs: Vec::new(),
        }
    }

    fn goto(&self, b: u8) -> Option<u32> {
        self.next
            .iter()
            .find_map(|&(ch, target)| if ch == b { Some(target) } else { None })
    }

    fn set_goto(&mut self, b: u8, target: u32) {
        for entry in &mut self.next {
            if entry.0 == b {
                entry.1 = target;
                return;
            }
        }
        self.next.push((b, target));
    }
}

/// A matched entity occurrence `[start_byte .. end_byte)` in the rolling window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopedEntityMatch {
    pub start: usize,
    pub end: usize,
    pub span_id: u32,
}

/// Compiled Aho-Corasick automaton over `SpanStore` entity keys.
#[derive(Debug, Clone, Default)]
pub struct EntityScopeMatcher {
    nodes: Vec<AcNode>,
}

impl EntityScopeMatcher {
    #[must_use]
    pub fn build(spans: &[FactSpan]) -> Self {
        let mut nodes = vec![AcNode::new()];

        for sp in spans {
            let eb = sp.entity.as_bytes();
            if eb.is_empty() {
                continue;
            }
            let mut state = 0u32;
            for &raw_b in eb {
                let b = raw_b.to_ascii_lowercase();
                if let Some(nxt) = nodes[state as usize].goto(b) {
                    state = nxt;
                } else {
                    let new_id = nodes.len() as u32;
                    nodes.push(AcNode::new());
                    nodes[state as usize].set_goto(b, new_id);
                    state = new_id;
                }
            }
            let len_u16 = eb.len().min(u16::MAX as usize) as u16;
            nodes[state as usize].outputs.push((len_u16, sp.id));
        }

        // BFS failure links
        let mut q = VecDeque::new();
        let root_transitions = nodes[0].next.clone();
        for (_, child) in root_transitions {
            nodes[child as usize].fail = 0;
            q.push_back(child);
        }

        while let Some(u) = q.pop_front() {
            let transitions = nodes[u as usize].next.clone();
            let u_fail = nodes[u as usize].fail;
            for (ch, v) in transitions {
                let mut f = u_fail;
                let fail_target = loop {
                    if let Some(nxt) = nodes[f as usize].goto(ch) {
                        break nxt;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = nodes[f as usize].fail;
                };
                nodes[v as usize].fail = fail_target;
                if fail_target != 0 {
                    let inherited = nodes[fail_target as usize].outputs.clone();
                    nodes[v as usize].outputs.extend(inherited);
                }
                q.push_back(v);
            }
        }

        Self { nodes }
    }

    /// Scans `window` in `O(W)` without heap allocation, writing longest-match-disambiguated
    /// entity occurrences into `out`.
    pub fn scan_into(&self, window: &[u8], out: &mut Vec<ScopedEntityMatch>) {
        out.clear();
        if self.nodes.len() <= 1 || window.is_empty() {
            return;
        }
        let mut state = 0u32;
        for (idx, &raw_b) in window.iter().enumerate() {
            let b = raw_b.to_ascii_lowercase();
            state = loop {
                if let Some(nxt) = self.nodes[state as usize].goto(b) {
                    break nxt;
                }
                if state == 0 {
                    break 0;
                }
                state = self.nodes[state as usize].fail;
            };

            let end = idx + 1;
            for &(len_u16, span_id) in &self.nodes[state as usize].outputs {
                let len = len_u16 as usize;
                let start = end.saturating_sub(len);
                // Longest-match disambiguation: if a shorter prefix entity (e.g. "Babelea")
                // started at the exact same offset where a longer entity ("Babelea-preview")
                // now completes, supersede the shorter prefix match!
                out.retain(|prev| !(prev.start == start && (prev.end - prev.start) < len));
                // Also skip inserting a shorter suffix match if an enclosing longer match already covers [start..end].
                let enclosed = out.iter().any(|prev| {
                    prev.start <= start && prev.end >= end && (prev.end - prev.start) > len
                });
                if !enclosed {
                    out.push(ScopedEntityMatch {
                        start,
                        end,
                        span_id,
                    });
                }
            }
        }
    }

    /// Resolves which entity owns the attribute cursor at `trigger_pos` (nearest preceding entity end).
    /// Returns `Some(best_start)` of the nearest entity occurrence ending at or before `trigger_pos`,
    /// allowing all spans sharing that exact entity string (same `start..end`) to participate while
    /// excluding earlier superseded entities in multi-entity sentences.
    #[must_use]
    pub fn nearest_entity_span_before(
        matches: &[ScopedEntityMatch],
        trigger_pos: usize,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for m in matches {
            if m.end <= trigger_pos {
                match best {
                    None => best = Some((m.start, m.end)),
                    Some((_, best_end)) if m.end >= best_end => best = Some((m.start, m.end)),
                    _ => {}
                }
            }
        }
        best
    }
}
