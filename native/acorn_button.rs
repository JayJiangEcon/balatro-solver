// The player can see whether Use is enabled. Never export the shuffled
// joker identities, editions or order. Never step the game to test a move.
fn intersect_use_button(projected: &Game, table: &Game, shape: [usize; 5],
                        tm: &mut [u8], em: &mut [u8]) {
    let t = ActionType::UseConsumable.index();
    if tm[t] == 0 || !projected.gs.blind.as_ref().is_some_and(|b|
        !b.disabled && b.key.is_some_and(|k| k.key() == "bl_final_acorn")) { return; }
    let width: usize = shape.iter().sum();
    let row = &mut em[t*width..(t+1)*width];
    for (i, visible) in projected.gs.areas.consumables().iter().enumerate() {
        let slot = shape[0] + shape[1] + i;
        if row[slot] == 0 || !matches!(visible.name(), "The Wheel of Fortune" | "Ectoplasm" | "Hex") { continue; }
        let id = table.gs.areas.consumables()[i].sort_id;
        if !table.consumable_usable(id, true) { row[slot] = 0; }
    }
    tm[t] = u8::from(row.contains(&1));
}
