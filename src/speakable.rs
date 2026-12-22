//! The contract every backend shares: text with nothing pronounceable is short silence, not an error.

/// Length of that silence, in tenths of a second (the Supertonic backend's `silence()` is 0.1 s).
const SILENCE_DIVISOR: usize = 10;

/// `text` ready for a model (a NUL byte, which no C string holds, becomes a space), or `None`
/// when nothing in it can be said: return [`silence`].
pub fn speakable(text: &str) -> Option<String> {
    let text = text.replace('\0', " ");
    text.chars().any(char::is_alphanumeric).then_some(text)
}

pub fn silence(sample_rate: u32) -> Vec<f32> {
    vec![0.0; sample_rate as usize / SILENCE_DIVISOR]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_alphanumeric_text_is_speakable_and_nul_is_a_space() {
        for t in ["", "—", "-", "§", "\"", "~", " \0 "] {
            assert!(speakable(t).is_none(), "{t:?}");
        }
        assert_eq!(speakable("a\0b").as_deref(), Some("a b"));
    }
}
