//! Numerical conventions shared by the engine and the Python research boundary.
//! No changes in evaluation order or intermediate rounding are allowed here.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

pub fn floor_div(a: i64, b: i64) -> i64 {
    let q = a / b;
    let r = a % b;
    q - i64::from(r != 0 && (r < 0) != (b < 0))
}

pub fn modulo(a: i64, b: i64) -> i64 {
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) {
        r + b
    } else {
        r
    }
}

pub fn round(x: f64) -> i64 {
    let v = x.round_ties_even();
    assert!(
        v >= i64::MIN as f64 && v < -(i64::MIN as f64),
        "round outside i64"
    );
    v as i64
}

/// Decimal formatting rounds the *original* binary value to nearest, ties
/// to even. Multiplying by a power of ten first would round twice (2.675).
pub fn round_ndigits(x: f64, digits: i32) -> f64 {
    if !x.is_finite() || x == 0.0 || digits > 323 {
        return x;
    }
    if digits < -308 {
        return 0.0f64.copysign(x);
    }
    if digits >= 0 {
        return format!("{:.*}", digits as usize, x).parse().unwrap();
    }
    let scale = BigInt::from(10).pow(digits.unsigned_abs());
    let ratio = BigRational::from_float(x.abs()).unwrap() / &scale;
    let mut q = ratio.to_integer();
    let twice_remainder = (ratio.numer() % ratio.denom()) << 1;
    if twice_remainder > *ratio.denom() || (twice_remainder == *ratio.denom() && q.bit(0)) {
        q += 1;
    }
    (q * scale).to_f64().unwrap().copysign(x)
}

/// Neumaier compensated summation, including the final finite correction.
pub fn sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0);
    for x in xs {
        let t = hi + x;
        lo += if hi.abs() >= x.abs() {
            (hi - t) + x
        } else {
            (x - t) + hi
        };
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() {
        hi + lo
    } else {
        hi
    }
}

/// Maintain non-overlapping partials as in math.fsum. The last sticky bit
/// distinguishes a true half-way result from one just above or below it.
pub fn fsum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut parts: Vec<f64> = Vec::new();
    let mut special = 0.0;
    for mut x in xs {
        if !x.is_finite() {
            special += x;
            continue;
        }
        let mut i = 0;
        for j in 0..parts.len() {
            let mut y = parts[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                parts[i] = lo;
                i += 1;
            }
            x = hi;
        }
        parts.truncate(i);
        if x != 0.0 {
            parts.push(x);
        }
    }
    if special != 0.0 {
        return special;
    }
    let mut hi = parts.pop().unwrap_or(0.0);
    while let Some(y) = parts.pop() {
        let x = hi;
        hi = x + y;
        let lo = y - (hi - x);
        if lo != 0.0 {
            if parts
                .last()
                .is_some_and(|p| p.is_sign_positive() == lo.is_sign_positive())
            {
                let twice = lo + lo;
                let rounded = hi + twice;
                if rounded - hi == twice {
                    hi = rounded
                }
            }
            break;
        }
    }
    hi
}

pub fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    let n = v.len();
    let (lower, mid, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *mid
    } else {
        (*lower.iter().max_by(|a, b| a.total_cmp(b)).unwrap() + *mid) / 2.0
    }
}

pub fn quantiles(xs: &[f64], n: usize, inclusive: bool) -> Vec<f64> {
    assert!(!xs.is_empty() && n > 0);
    if xs.len() == 1 {
        return vec![xs[0]; n - 1];
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let scale = if inclusive { v.len() - 1 } else { v.len() + 1 };
    (1..n)
        .map(|i| {
            let index = i * scale / n;
            let base = if inclusive {
                index
            } else {
                index.clamp(1, v.len() - 1)
            };
            let d = (i * scale) as f64 - (base * n) as f64;
            let j = base - usize::from(!inclusive);
            (v[j] * (n as f64 - d) + v[j + 1] * d) / n as f64
        })
        .collect()
}

// Accumulate exact dyadic mantissas against one shared denominator. A
// round-to-odd integer square root leaves enough guard bits for the final
// float conversion to be correctly rounded, even close to a midpoint.
fn deviation(xs: &[f64], ddof: usize) -> f64 {
    assert!(xs.len() > ddof);
    let parts: Vec<_> = xs
        .iter()
        .map(|&x| {
            let bits = x.to_bits();
            let exp = ((bits >> 52) & 2047) as i32;
            let significand = (bits & ((1 << 52) - 1)) | if exp == 0 { 0 } else { 1 << 52 };
            let m = if x.is_sign_negative() {
                -(significand as i64)
            } else {
                significand as i64
            };
            (m, exp.max(1) - 1075)
        })
        .collect();
    let shift = parts
        .iter()
        .filter(|(m, _)| *m != 0)
        .map(|(_, e)| *e)
        .min()
        .unwrap_or(0);
    let (mut sx, mut sxx) = (BigInt::zero(), BigInt::zero());
    for (m, e) in parts {
        if m == 0 {
            continue;
        }
        let x = BigInt::from(m) << (e - shift) as usize;
        sxx += &x * &x;
        sx += x;
    }
    let mut a = (sxx * xs.len() - &sx * &sx).into_parts().1;
    if a.is_zero() {
        return 0.0;
    }
    let mut b = BigUint::from(xs.len()) * (xs.len() - ddof);
    let q = (a.bits() as i32 - b.bits() as i32 - 109).div_euclid(2);
    if q < 0 {
        a <<= (-2 * q) as usize
    } else {
        b <<= (2 * q) as usize
    }
    let mut root = (&a / &b).sqrt();
    if &root * &root * &b != a {
        root.set_bit(0, true)
    }
    let exponent = q + shift;
    let frac = if exponent < 0 {
        BigRational::new_raw(root.into(), BigInt::one() << (-exponent) as usize)
    } else {
        BigRational::from_integer((root << exponent as usize).into())
    };
    frac.to_f64().unwrap()
}

pub fn pstdev(xs: &[f64]) -> f64 {
    deviation(xs, 0)
}
pub fn stdev(xs: &[f64]) -> f64 {
    deviation(xs, 1)
}

pub fn grouped(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    if n < 0 {
        out.push('-')
    }
    for (i, c) in digits.chars().enumerate() {
        if i != 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',')
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signs_and_ties() {
        assert_eq!((floor_div(-5, 2), modulo(-5, 2)), (-3, 1));
        assert_eq!((floor_div(5, -2), modulo(5, -2)), (-3, -1));
        assert_eq!([round(-2.5), round(0.5), round(1.5)], [-2, 0, 2]);
        assert_eq!(round_ndigits(2.675, 2), 2.67);
        assert_eq!(round_ndigits(250.0, -2), 200.0);
        assert_eq!(round_ndigits(-350.0, -2), -400.0);
        assert_eq!(grouped(i64::MIN), "-9,223,372,036,854,775,808");
    }

    #[test]
    fn recover_low_bits() {
        let xs = [1e16, 1.0, -1e16];
        assert_eq!(sum(xs), 1.0);
        assert_eq!(fsum(xs), 1.0);
        assert_eq!(fsum([1e16, 1.0, 1e-16]), 1e16 + 2.0);
        assert_eq!(median(&[4., 1., 3., 5.]), 3.5);
        assert_eq!(quantiles(&[1., 2., 3., 4.], 4, false), [1.25, 2.5, 3.75]);
        assert_eq!(stdev(&[1., 2., 3.]), 1.0);
        assert_eq!(pstdev(&[1., 2., 3.]), 0.816496580927726);
    }
}
