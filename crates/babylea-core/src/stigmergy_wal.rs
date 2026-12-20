//! Append-only IEEE CRC32 Write-Ahead Log (`.bstig`) and decay compactor for
//! persistent Stigmergy associative pheromone weights (`#![forbid(unsafe_code)]`).

use crate::shard::{CsrAssocGraph, crc32_ieee};

const BSTIG_MAGIC: &[u8; 8] = b"BSTIG\x01\x00\x00";
const RECORD_LEN: usize = 16;

/// WAL operation tag inside a 16-byte `.bstig` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StigWalOp {
    /// Saturating add `val_q8` onto `(src, dst)`.
    Reinforce = 1,
    /// Overwrite `(src, dst)` with exact `val_q8` (`0` deletes).
    Set = 2,
    /// Multiply all active Stigmergy weights by `val_q8 / 256` and prune zeros.
    DecayAll = 3,
}

impl StigWalOp {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Reinforce),
            2 => Some(Self::Set),
            3 => Some(Self::DecayAll),
            _ => None,
        }
    }
}

/// Error returned when a `.bstig` header itself is invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StigWalError {
    InvalidMagic,
    TruncatedHeader,
}

/// Result summary from replaying a `.bstig` WAL buffer with torn-tail recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalReplayReport {
    pub applied_records: usize,
    /// Non-zero if a crash left an incomplete or CRC-corrupted trailing record that was safely discarded.
    pub discarded_tail_bytes: usize,
}

/// Stateless encoder, torn-tail-safe replayer, and decay compactor for `.bstig` WAL streams.
pub struct StigmergyWal;

impl StigmergyWal {
    /// Initializes a new `.bstig` WAL buffer containing the 8-byte magic header.
    #[must_use]
    pub fn new_stream() -> Vec<u8> {
        BSTIG_MAGIC.to_vec()
    }

    /// Appends a single 16-byte CRC32-protected record to an existing `.bstig` stream.
    pub fn append_record(stream: &mut Vec<u8>, op: StigWalOp, src: u32, dst: u32, val_q8: u8) {
        if stream.is_empty() {
            stream.extend_from_slice(BSTIG_MAGIC);
        }
        let mut rec = [0u8; RECORD_LEN];
        rec[0] = op as u8;
        rec[1] = val_q8;
        rec[4..8].copy_from_slice(&src.to_le_bytes());
        rec[8..12].copy_from_slice(&dst.to_le_bytes());
        let crc = crc32_ieee(&rec[..12]);
        rec[12..16].copy_from_slice(&crc.to_le_bytes());
        stream.extend_from_slice(&rec);
    }

    /// Replays a `.bstig` WAL stream onto `graph`.
    ///
    /// Any incomplete or CRC-corrupted tail record (e.g. power loss mid-append) stops replay cleanly
    /// at the last valid record boundary without losing committed history.
    pub fn replay_recovering_tail(
        bytes: &[u8],
        graph: &mut CsrAssocGraph,
    ) -> Result<WalReplayReport, StigWalError> {
        if bytes.len() < 8 {
            return Err(StigWalError::TruncatedHeader);
        }
        if &bytes[..8] != BSTIG_MAGIC {
            return Err(StigWalError::InvalidMagic);
        }

        let mut pos = 8usize;
        let mut applied = 0usize;

        while pos + RECORD_LEN <= bytes.len() {
            let rec = &bytes[pos..pos + RECORD_LEN];
            let expected_crc = u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]);
            let actual_crc = crc32_ieee(&rec[..12]);
            let Some(op) = StigWalOp::from_u8(rec[0]) else {
                break;
            };
            if expected_crc != actual_crc {
                break;
            }
            let val_q8 = rec[1];
            let src = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
            let dst = u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);

            match op {
                StigWalOp::Reinforce => graph.reinforce_stigmergy(src, dst, val_q8),
                StigWalOp::Set => graph.set_stigmergy_bonus(src, dst, val_q8),
                StigWalOp::DecayAll => apply_decay_in_place(graph, val_q8),
            }
            pos += RECORD_LEN;
            applied += 1;
        }

        Ok(WalReplayReport {
            applied_records: applied,
            discarded_tail_bytes: bytes.len() - pos,
        })
    }

    /// Applies multiplicative decay (`retention_q8 / 256`), prunes zeroed pheromone entries,
    /// and emits a minimal deterministic compacted `.bstig` snapshot.
    #[must_use]
    pub fn compact_with_decay(graph: &mut CsrAssocGraph, retention_q8: u8) -> Vec<u8> {
        apply_decay_in_place(graph, retention_q8);
        let mut pairs: Vec<((u32, u32), u8)> = graph
            .stigmergy_entries()
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        pairs.sort_by_key(|&(k, _)| k);

        let mut out = Self::new_stream();
        for ((src, dst), w) in pairs {
            if w > 0 {
                Self::append_record(&mut out, StigWalOp::Set, src, dst, w);
            }
        }
        out
    }
}

fn apply_decay_in_place(graph: &mut CsrAssocGraph, retention_q8: u8) {
    let snapshot: Vec<((u32, u32), u8)> = graph
        .stigmergy_entries()
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    for ((src, dst), old_w) in snapshot {
        let decayed = ((u16::from(old_w) * u16::from(retention_q8)) >> 8) as u8;
        graph.set_stigmergy_bonus(src, dst, decayed);
    }
}
