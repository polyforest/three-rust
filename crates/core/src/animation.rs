use glam::{Quat, Vec3};

/// `AnimationClip`: how nodes move over some seconds.
#[derive(Clone, Debug, Default)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<Track>,
}

/// `KeyframeTrack`: what one node does.
#[derive(Clone, Debug)]
pub struct Track {
    /// Which node.
    pub node: usize,
    /// In seconds, each later than the one before.
    pub times: Vec<f32>,
    pub keys: Keys,
    /// Each value stays until the next, instead of turning into it.
    pub steps: bool,
}

/// A value for each time.
#[derive(Clone, Debug, PartialEq)]
pub enum Keys {
    Position(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

/// What a track sets at some moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Change {
    Position(Vec3),
    Rotation(Quat),
    Scale(Vec3),
}

impl Track {
    /// Its value at some second. Before the first and after the last it stays as it is there. A track without any
    /// changes nothing.
    pub fn sample(&self, second: f32) -> Option<Change> {
        let next = self.times.partition_point(|own| *own <= second);
        let last = self.times.len().checked_sub(1)?;
        let (from, to) = (next.saturating_sub(1), next.min(last));
        let span = self.times[to] - self.times[from];
        let part = if self.steps || span <= 0.0 { 0.0 } else { (second - self.times[from]) / span };
        let between = |own: &[Vec3]| own[from].lerp(own[to], part);
        Some(match &self.keys {
            Keys::Position(own) => Change::Position(between(own)),
            Keys::Scale(own) => Change::Scale(between(own)),
            Keys::Rotation(own) => Change::Rotation(own[from].slerp(own[to], part)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_track_goes_from_key_to_key() {
        let mut own = Track {
            node: 0,
            times: vec![1.0, 2.0, 4.0],
            keys: Keys::Position(vec![Vec3::ZERO, Vec3::X, Vec3::Y]),
            steps: false,
        };
        let at = |own: &Track, second| own.sample(second).unwrap();
        assert_eq!(at(&own, 0.0), Change::Position(Vec3::ZERO));
        assert_eq!(at(&own, 1.5), Change::Position(Vec3::X * 0.5));
        assert_eq!(at(&own, 3.0), Change::Position(Vec3::new(0.5, 0.5, 0.0)));
        assert_eq!(at(&own, 9.0), Change::Position(Vec3::Y));
        own.steps = true;
        assert_eq!(at(&own, 3.9), Change::Position(Vec3::X));
        own.times.clear();
        assert_eq!(own.sample(1.0), None);
    }
}
