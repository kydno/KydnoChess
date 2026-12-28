//! Neural network that rates a puzzle from the board before each solver move and the moves
//! of the solution. Needs no engine searches.
//!
//! Trained on 4.7 million Lichess puzzles. A small residual network reads every solver move
//! on its own, then a few dense layers turn the first `MAX_MOVES` of them into one rating.
//! Changing anything about the input means training again.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{conv2d, linear, ops::sigmoid, Conv2d, Conv2dConfig, Linear, VarBuilder};
use shakmaty::{Chess, Color, Move, Position, Role, Square};

use super::{count_captures, destination, glance, lead, Line};

const WEIGHTS: &[u8] = include_bytes!("../../data/puzzle_rating.safetensors");

/// Solver moves the network sees. Longer solutions still count by their length.
const MAX_MOVES: usize = 5;
const PLANES: usize = 24;
const SCALARS: usize = 32;
const CHANNELS: usize = 96;
const BLOCKS: usize = 6;
const MOVE_OUT: usize = 256;
/// Facts about the whole puzzle: a one-hot length and whether it ends in mate.
const LENGTHS: usize = 7;

struct Block {
    conv1: Conv2d,
    conv2: Conv2d,
    squeeze: Linear,
    excite: Linear,
}

impl Block {
    fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            conv1: conv(CHANNELS, vb.pp("conv1"))?,
            conv2: conv(CHANNELS, vb.pp("conv2"))?,
            squeeze: linear(CHANNELS, 24, vb.pp("se1"))?,
            excite: linear(24, CHANNELS, vb.pp("se2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv2.forward(&self.conv1.forward(x)?.relu()?)?;
        let mean = y.flatten_from(2)?.mean(D::Minus1)?;
        let gate = sigmoid(&self.excite.forward(&self.squeeze.forward(&mean)?.relu()?)?)?;
        (x + y.broadcast_mul(&gate.unsqueeze(2)?.unsqueeze(3)?)?)?.relu()
    }
}

fn conv(inputs: usize, vb: VarBuilder) -> Result<Conv2d> {
    let config = Conv2dConfig {
        padding: 1,
        ..Default::default()
    };
    conv2d(inputs, CHANNELS, 3, config, vb)
}

pub(super) struct Net {
    conv_in: Conv2d,
    scalars_in: Linear,
    blocks: Vec<Block>,
    move_out: Linear,
    head: [Linear; 3],
}

impl Net {
    pub(super) fn embedded() -> std::result::Result<Self, String> {
        Self::load().map_err(|e| format!("the puzzle rating network is damaged: {e}"))
    }

    fn load() -> Result<Self> {
        let vb = VarBuilder::from_slice_safetensors(WEIGHTS, DType::F32, &Device::Cpu)?;
        Ok(Self {
            conv_in: conv(PLANES, vb.pp("conv_in"))?,
            scalars_in: linear(SCALARS, CHANNELS, vb.pp("scalars_in"))?,
            blocks: (0..BLOCKS)
                .map(|i| Block::load(vb.pp(format!("blocks.{i}"))))
                .collect::<Result<_>>()?,
            move_out: linear(4 * CHANNELS + SCALARS, MOVE_OUT, vb.pp("ply_out"))?,
            head: [
                linear(MAX_MOVES * MOVE_OUT + LENGTHS + 1, 384, vb.pp("head1"))?,
                linear(384, 96, vb.pp("head2"))?,
                linear(96, 1, vb.pp("head3"))?,
            ],
        })
    }

    /// The rating on the Lichess puzzle scale.
    pub(super) fn rate(&self, line: &Line) -> std::result::Result<f32, String> {
        self.forward(line)
            .map_err(|e| format!("the puzzle rating network failed: {e}"))
    }

    fn forward(&self, line: &Line) -> Result<f32> {
        let device = &Device::Cpu;
        let moves: Vec<MoveInput> = (1..line.moves.len())
            .step_by(2)
            .take(MAX_MOVES)
            .map(|index| MoveInput::new(line, index))
            .collect();
        let n = moves.len();
        let planes: Vec<f32> = moves.iter().flat_map(|m| m.planes()).collect();
        let scalars: Vec<f32> = moves.iter().flat_map(|m| m.scalars).collect();
        let scalars = Tensor::from_vec(scalars, (n, SCALARS), device)?;
        let mut x = Tensor::from_vec(planes, (n, PLANES, 8, 8), device)?;
        let shift = self.scalars_in.forward(&scalars)?;
        x = self
            .conv_in
            .forward(&x)?
            .broadcast_add(&shift.unsqueeze(2)?.unsqueeze(3)?)?
            .relu()?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // What the board looks like overall, and at both ends of the solver's move.
        let x = x.flatten_from(2)?;
        let at = |pick: fn(&MoveInput) -> usize| -> Result<Tensor> {
            let squares: Vec<Tensor> = moves
                .iter()
                .enumerate()
                .map(|(i, m)| x.narrow(0, i, 1)?.narrow(2, pick(m), 1)?.squeeze(2))
                .collect::<Result<_>>()?;
            Tensor::cat(&squares, 0)
        };
        let seen = Tensor::cat(
            &[
                &x.mean(D::Minus1)?,
                &x.max(D::Minus1)?,
                &at(|m| m.marks[2])?,
                &at(|m| m.marks[3])?,
                &scalars,
            ],
            1,
        )?;
        let mut puzzle: Vec<f32> = self
            .move_out
            .forward(&seen)?
            .relu()?
            .flatten_all()?
            .to_vec1()?;
        puzzle.resize(MAX_MOVES * MOVE_OUT, 0.0);
        let solver_moves = line.moves.len() / 2;
        puzzle.extend((1..=LENGTHS).map(|i| bit(i == solver_moves.min(LENGTHS))));
        puzzle.push(bit(line.positions[line.moves.len()].is_checkmate()));

        let mut out = Tensor::from_vec(puzzle, (1, ()), device)?;
        out = self.head[0].forward(&out)?.relu()?;
        out = self.head[1].forward(&out)?.relu()?;
        let out: Vec<f32> = self.head[2].forward(&out)?.flatten_all()?.to_vec1()?;
        Ok(out[0] * 400.0 + 1500.0)
    }
}

fn bit(value: bool) -> f32 {
    f32::from(u8::from(value))
}

/// What the network sees of one solver move, from the solver's side of the board.
struct MoveInput {
    /// Per square: 0 for empty, 1-6 for the solver's pawn to king, 7-12 for the opponent's;
    /// then how often each side attacks it, up to 3.
    squares: [(usize, usize, usize); 64],
    /// From and to of the opponent's last move, the solver's move and the opponent's reply.
    /// 64 if there is none.
    marks: [usize; 6],
    scalars: [f32; SCALARS],
}

impl MoveInput {
    /// `index` is the solver's move in `line.moves`.
    fn new(line: &Line, index: usize) -> Self {
        let (position, after) = (&line.positions[index], &line.positions[index + 1]);
        let (mv, previous) = (line.moves[index], line.moves[index - 1]);
        let (us, board) = (position.turn(), position.board());
        let seen_from = |square: Square| {
            let flip = if us == Color::White { 0 } else { 56 };
            square.to_usize() ^ flip
        };

        let mut squares = [(0, 0, 0); 64];
        for square in Square::ALL {
            let piece = board
                .piece_at(square)
                .map_or(0, |p| p.role as usize + if p.color == us { 0 } else { 6 });
            let attacks = |color| {
                let attackers = board.attacks_to(square, color, board.occupied());
                attackers.count().min(3)
            };
            squares[seen_from(square)] = (piece, attacks(us), attacks(!us));
        }

        let mut marks = [64; 6];
        for (i, mv) in line.moves[index - 1..].iter().take(3).enumerate() {
            marks[2 * i] = seen_from(mv.from().unwrap_or(mv.to()));
            marks[2 * i + 1] = seen_from(destination(*mv));
        }

        Self {
            squares,
            marks,
            scalars: scalars(position, after, mv, previous),
        }
    }

    fn planes(&self) -> Vec<f32> {
        let mut planes = vec![0.0; PLANES * 64];
        for (square, &(piece, ours, theirs)) in self.squares.iter().enumerate() {
            if piece > 0 {
                planes[(piece - 1) * 64 + square] = 1.0;
            }
            for i in 0..3 {
                planes[(12 + i) * 64 + square] = bit(ours > i);
                planes[(15 + i) * 64 + square] = bit(theirs > i);
            }
        }
        for (i, &square) in self.marks.iter().enumerate() {
            if square < 64 {
                planes[(18 + i) * 64 + square] = 1.0;
            }
        }
        planes
    }
}

fn scalars(position: &Chess, after: &Chess, mv: Move, previous: Move) -> [f32; SCALARS] {
    let legal = position.legal_moves();
    let limit = |value: i32| value.clamp(-100, 100);
    let (ours, _) = glance(position, mv);
    let (mut better, mut equal, mut checks, mut best_other) = (0, 0, 0, -100);
    for &other in &legal {
        let (value, check) = glance(position, other);
        checks += i32::from(check);
        if other != mv {
            better += i32::from(value > ours);
            equal += i32::from(value == ours);
            best_other = best_other.max(value);
        }
    }
    let captures = legal.iter().filter(|m| m.is_capture()).count();
    let numbers = [
        legal.len() as f32 / 40.0,
        captures as f32 / 8.0,
        after.legal_moves().len() as f32 / 40.0,
        limit(lead(position)) as f32 / 10.0,
        checks as f32 / 8.0,
        limit(ours) as f32 / 10.0,
        better as f32 / 8.0,
        equal as f32 / 8.0,
        limit(best_other) as f32 / 10.0,
        threat(position),
        threat(after),
    ];
    let flags = [
        position.is_check(),
        after.is_check(),
        mv.is_capture(),
        mv.is_promotion(),
        after.is_checkmate(),
        mv.is_capture() && mv.to() == previous.to(),
        mv.is_castle(),
        mv.is_en_passant(),
    ];

    let mut out = [0.0; SCALARS];
    for (slot, number) in out.iter_mut().zip(numbers) {
        *slot = number.clamp(-4.0, 4.0);
    }
    for (slot, flag) in out[11..].iter_mut().zip(flags) {
        *slot = bit(flag);
    }
    out[19 + mv.role() as usize] = 1.0;
    out[26 + mv.capture().map_or(0, |role: Role| role as usize)] = 1.0;
    out
}

/// Material the other side could win if the side to move passed, scaled for the network.
/// It learned "in check, so passing is impossible" as the lowest value.
fn threat(position: &Chess) -> f32 {
    let Ok(passed) = position.clone().swap_turn() else {
        return -4.0;
    };
    let gain = count_captures(&passed, -200, 200, &mut 200) - lead(&passed);
    gain.clamp(-100, 100) as f32 / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lichess puzzles with the ratings the network gave in training (PyTorch).
    const EXPECTED: &[(&str, &str, f32)] = &[
        (
            "r3kb1r/1b3qpp/p1np4/3N4/4PnN1/1Q6/PPP2PPP/3R1RK1 b kq - 1 16",
            "c6e5 g4e5 f4e2 g1h1 d6e5 b3a4",
            1986.48,
        ),
        (
            "r1b2rk1/5p2/p2qp1p1/1p1p4/3Q4/P1N5/1P3PPP/R3R1K1 b - - 0 21",
            "c8b7 c3e4 e6e5 e4d6 e5d4 d6b7",
            1755.49,
        ),
        (
            "k1r5/pp3p2/4p1p1/3pP1P1/5P2/3q4/1R4B1/K6Q b - - 3 41",
            "c8c4 h1h8 c4c8 h8c8",
            948.83,
        ),
        (
            "7k/1R1R2p1/7p/4Bp2/2r5/8/P4PPP/6K1 w - - 0 28",
            "d7g7 c4c1",
            502.21,
        ),
        (
            "5b1k/1R3BN1/2pp3p/4p3/3nP1Q1/6KP/2q2PP1/r7 b - - 0 36",
            "a1a3 f2f3 d4f3 g2f3",
            2163.57,
        ),
        (
            "2r3k1/3q2b1/1p1p1pp1/pNnPp3/P3Pn2/1P2B2P/2B1QPP1/2R3K1 w - - 4 33",
            "f2f3 f4e2",
            830.46,
        ),
        (
            "8/R7/8/8/4P1K1/1r4P1/pk4P1/8 w - - 0 67",
            "e4e5 b3a3",
            1503.37,
        ),
    ];

    #[test]
    fn gives_the_same_ratings_as_in_training() {
        let net = Net::embedded().unwrap();
        for (fen, moves, expected) in EXPECTED {
            let moves: Vec<String> = moves.split(' ').map(String::from).collect();
            let rating = net.rate(&Line::parse(fen, &moves).unwrap()).unwrap();
            assert!(
                (rating - expected).abs() < 0.5,
                "{fen}: {rating}, expected {expected}"
            );
        }
    }
}
