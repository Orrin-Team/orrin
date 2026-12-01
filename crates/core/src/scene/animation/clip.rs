use glam::{Quat, Vec4};

/// Which part of a joint's local transform a track drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    Translation,
    Rotation,
    Scale,
}

/// glTF's three interpolations, which are also the only three a clip has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Step,
    Linear,
    CubicSpline,
}

/// One property of one joint over time.
///
/// The joint is a name, not an index: a clip binds to a skeleton by name when
/// it is first played on it (see [`Rig::bind`](super::Rig::bind)), which is what
/// lets one clip drive every skeleton that has the joints it names.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub joint: String,
    pub property: Property,
    pub interpolation: Interpolation,
    /// Seconds, ascending.
    pub times: Vec<f32>,
    /// `xyz` for a translation or a scale, a quaternion's `xyzw` for a
    /// rotation. One a key, or three for a cubic spline: in-tangent, value,
    /// out-tangent, as glTF lays them out.
    pub values: Vec<Vec4>,
}

/// A named set of tracks, as one glTF animation is.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub name: String,
    /// The last key of the longest track, in seconds.
    pub duration: f32,
    pub tracks: Vec<Track>,
}

impl Clip {
    pub fn new(name: String, tracks: Vec<Track>) -> Self {
        let duration = tracks
            .iter()
            .filter_map(|track| track.times.last().copied())
            .fold(0.0, f32::max);
        Self {
            name,
            duration,
            tracks,
        }
    }
}

impl Track {
    fn key(&self, index: usize) -> Vec4 {
        match self.interpolation {
            Interpolation::CubicSpline => self.values[index * 3 + 1],
            _ => self.values[index],
        }
    }

    /// The value at `time`, clamped to the first and last keys.
    ///
    /// `cursor` is the key this track last sampled from, kept by the caller
    /// between frames: playback moves forward by a key or two a frame, so the
    /// interval is found by stepping from it rather than by a search, and a
    /// search happens only when time went backwards — a loop wrapped, or a
    /// script set it.
    pub fn sample(&self, time: f32, cursor: &mut u32) -> Vec4 {
        let count = self.times.len();
        if count < 2 || time <= self.times[0] {
            return self.key(0);
        }
        if time >= self.times[count - 1] {
            *cursor = (count - 2) as u32;
            return self.key(count - 1);
        }
        let mut at = (*cursor as usize).min(count - 2);
        if self.times[at] <= time {
            while self.times[at + 1] <= time {
                at += 1;
            }
        } else {
            at = self.times.partition_point(|&t| t <= time) - 1;
        }
        *cursor = at as u32;

        let (t0, t1) = (self.times[at], self.times[at + 1]);
        let span = t1 - t0;
        let u = if span > 0.0 { (time - t0) / span } else { 0.0 };
        let rotation = self.property == Property::Rotation;
        match self.interpolation {
            Interpolation::Step => self.key(at),
            Interpolation::Linear if rotation => {
                let a = Quat::from_vec4(self.values[at]);
                let b = Quat::from_vec4(self.values[at + 1]);
                Vec4::from(a.slerp(b, u))
            }
            Interpolation::Linear => self.values[at].lerp(self.values[at + 1], u),
            Interpolation::CubicSpline => {
                let p0 = self.values[at * 3 + 1];
                let m0 = self.values[at * 3 + 2] * span;
                let p1 = self.values[(at + 1) * 3 + 1];
                let m1 = self.values[(at + 1) * 3] * span;
                let (u2, u3) = (u * u, u * u * u);
                let value = p0 * (2.0 * u3 - 3.0 * u2 + 1.0)
                    + m0 * (u3 - 2.0 * u2 + u)
                    + p1 * (-2.0 * u3 + 3.0 * u2)
                    + m1 * (u3 - u2);
                if rotation {
                    value.normalize_or(Vec4::W)
                } else {
                    value
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(interpolation: Interpolation, values: Vec<Vec4>) -> Track {
        // Three keys a second apart.
        Track {
            joint: "j".into(),
            property: Property::Translation,
            interpolation,
            times: vec![0.0, 1.0, 2.0],
            values,
        }
    }

    /// The cursor is a cache, never an input: sampling the same time from any
    /// cursor, forwards or backwards, gives the same value.
    #[test]
    fn the_cursor_never_changes_the_answer() {
        let linear = track(
            Interpolation::Linear,
            vec![Vec4::ZERO, Vec4::X, Vec4::new(3.0, 0.0, 0.0, 0.0)],
        );
        for &time in &[0.25, 1.5, 0.5, 1.99, 0.0, 2.5, 1.0] {
            let fresh = linear.sample(time, &mut 0);
            for start in 0..3 {
                let mut cursor = start;
                assert_eq!(
                    linear.sample(time, &mut cursor),
                    fresh,
                    "t={time} from {start}"
                );
            }
        }
        assert_eq!(linear.sample(1.5, &mut 0).x, 2.0);
        let step = track(
            Interpolation::Step,
            vec![Vec4::ZERO, Vec4::X, Vec4::new(3.0, 0.0, 0.0, 0.0)],
        );
        assert_eq!(step.sample(1.9, &mut 0).x, 1.0);
    }
}
