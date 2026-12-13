//! Match random.Random(seed).choices(xs, k=len(xs)) with equal weights.
//! The seed is a single positive 32-bit integer in the bid experiment.
//! A different PRNG changes the percentile bounds shown to the user.
const N: usize = 624;
pub(super) struct Random {
    state: [u32; N],
    next: usize,
}
impl Random {
    pub fn new(seed: u32) -> Self {
        // MT19937 init_by_array with the one-word seed key.
        let mut state = [0u32; N];
        state[0] = 19_650_218;
        for i in 1..N {
            let last = state[i - 1];
            state[i] = 1_812_433_253_u32
                .wrapping_mul(last ^ (last >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1usize;
        for (rounds, multiplier) in [(N, 1_664_525_u32), (N - 1, 1_566_083_941_u32)] {
            for _ in 0..rounds {
                let last = state[i - 1];
                state[i] ^= multiplier.wrapping_mul(last ^ (last >> 30));
                state[i] = if rounds == N {
                    state[i].wrapping_add(seed)
                } else {
                    state[i].wrapping_sub(i as u32)
                };
                i += 1;
                if i == N {
                    state[0] = state[N - 1];
                    i = 1;
                }
            }
        }
        state[0] = 0x8000_0000;
        Self { state, next: N }
    }

    fn word(&mut self) -> u32 {
        if self.next == N {
            for i in 0..N {
                let bits = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
                self.state[i] = self.state[(i + 397) % N]
                    ^ (bits >> 1)
                    ^ if bits & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.next = 0;
        }
        let mut x = self.state[self.next];
        self.next += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c_5680;
        x ^= (x << 15) & 0xefc6_0000;
        x ^ (x >> 18)
    }
    fn random(&mut self) -> f64 {
        let high = u64::from(self.word() >> 5);
        let low = u64::from(self.word() >> 6);
        ((high << 26) | low) as f64 / (1u64 << 53) as f64
    }
    pub fn choices<'a, T>(&'a mut self, values: &'a [T]) -> impl Iterator<Item = &'a T> {
        (0..values.len()).map(|_| &values[(self.random() * values.len() as f64) as usize])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn seeded_draws_match_python() {
        let mut rng = super::Random::new(super::super::SEED);
        for x in [
            0.9012618933330466,
            0.8306896776240837,
            0.34288237299353264,
            0.04547030294368226,
            0.018090838380912966,
            0.381299200028844,
            0.49467669206330966,
            0.42350836620994914,
        ] {
            assert_eq!(rng.random(), x);
        }
    }
}
