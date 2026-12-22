use super::*;

#[test]
fn numbers_and_times_are_not_cut_at_their_dot_or_colon() {
    // The first 150-char window ends inside the number.
    for number in ["3.5", "12:30", "example.lv"] {
        let text = format!(
            "{}{number} metri garumā un vēl daži vārdi",
            "vārds ".repeat(24)
        );
        let p = pieces(&text, "lv");
        assert!(p.len() > 1, "{p:?}");
        assert!(
            p.iter().any(|s| s.contains(number)),
            "{number} split: {p:?}"
        );
    }
}

#[test]
fn blank_text_is_one_piece() {
    assert_eq!(pieces("  ", "lv"), [""]);
}
