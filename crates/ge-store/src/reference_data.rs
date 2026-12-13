//! The reviewed, versioned reference files shared with the research code.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::LazyLock;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BuyLimitGroup {
    pub group_id: i64,
    pub name: String,
    pub item_ids: Vec<i64>,
    pub source: String,
    pub verified_at: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FamilyItem {
    #[serde(alias = "id")]
    pub item_id: i64,
    pub name: String,
    pub variant: String,
    #[serde(default = "single")]
    pub doses: i64,
}
fn single() -> i64 {
    1
}

#[derive(Clone, Debug, Serialize)]
pub struct ItemFamily {
    pub name: String,
    pub kind: String,
    pub items: Vec<FamilyItem>,
    pub pairs: Vec<(i64, i64)>,
    pub reversible: bool,
}

pub fn load_tax_exempt() -> &'static BTreeSet<i64> {
    #[derive(Deserialize)]
    struct Exempt {
        id: i64,
    }
    static EXEMPT: LazyLock<BTreeSet<i64>> = LazyLock::new(|| {
        serde_json::from_str::<Vec<Exempt>>(include_str!(
            "../../../src/ge_advisor/data/tax_exempt.json"
        ))
        .expect("tax reference")
        .into_iter()
        .map(|e| e.id)
        .collect()
    });
    &EXEMPT
}

pub fn load_buy_limit_groups() -> &'static [BuyLimitGroup] {
    static GROUPS: LazyLock<Vec<BuyLimitGroup>> = LazyLock::new(|| {
        serde_json::from_str(include_str!(
            "../../../src/ge_advisor/data/buy_limit_groups.json"
        ))
        .expect("limit groups")
    });
    &GROUPS
}

pub fn load_item_families() -> &'static [ItemFamily] {
    #[derive(Deserialize)]
    struct Conversion {
        free: bool,
        reversible: bool,
    }
    #[derive(Deserialize)]
    struct Family {
        name: String,
        kind: String,
        items: Vec<FamilyItem>,
        pairs: Vec<(i64, i64)>,
        conversions: Vec<Conversion>,
    }
    static FAMILIES: LazyLock<Vec<ItemFamily>> = LazyLock::new(|| {
        let entries: Vec<Family> = serde_json::from_str(include_str!(
            "../../../src/ge_advisor/data/item_families.json"
        ))
        .expect("item families");
        entries
            .into_iter()
            .map(|f| ItemFamily {
                name: f.name,
                kind: f.kind,
                items: f.items,
                pairs: f.pairs,
                reversible: f.conversions.iter().all(|c| c.free && c.reversible),
            })
            .collect()
    });
    &FAMILIES
}

/// R27 recipes, including exact fractional yields and consumables.
pub fn load_conversions() -> &'static [ge_core::conversions::Conversion] {
    static CONVERSIONS: LazyLock<Vec<ge_core::conversions::Conversion>> = LazyLock::new(|| {
        serde_json::from_str(include_str!(
            "../../../src/ge_advisor/data/conversions.json"
        ))
        .expect("reviewed conversion reference")
    });
    &CONVERSIONS
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reviewed_references() {
        assert_eq!(load_tax_exempt().len(), 45);
        assert!(
            load_buy_limit_groups()
                .iter()
                .any(|g| g.item_ids.contains(&2434))
        );
        assert!(
            load_item_families()
                .iter()
                .any(|f| f.name == "Prayer potion" && f.reversible)
        );
    }

    #[test]
    fn exact_conversion_recipes() {
        let recipes = load_conversions();
        let keys: BTreeSet<_> = recipes.iter().map(|c| &c.key).collect();
        assert_eq!(keys.len(), recipes.len());
        assert!(recipes.len() >= 50);
        let mut fractional = false;
        for c in recipes {
            assert!(c.actions_per_hour > 0 && !c.inputs.is_empty());
            assert_eq!(c.legs.len(), 2);
            assert!(c.legs.chars().all(|side| matches!(side, 'P' | 'X')));
            assert!(
                !c.requirements.is_empty()
                    && c.source.starts_with("https://oldschool.runescape.wiki/w/")
            );
            for leg in c.bought().chain(&c.outputs) {
                assert!(leg.qty > 0.into());
                fractional |= leg.qty == ge_core::conversions::Qty::new(144, 5);
            }
            if c.key.starts_with("alch:") {
                assert!(c.outputs.is_empty() && c.coins_out > 0);
                assert_eq!(c.actions_per_hour, 1200);
                assert_eq!(c.consumables.len(), 1);
                assert_eq!(c.consumables[0].item_id, 561);
            } else {
                assert!(!c.outputs.is_empty() && c.coins_out == 0);
            }
        }
        assert!(fractional);
    }
}
