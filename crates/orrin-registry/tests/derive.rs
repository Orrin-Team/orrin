//! `#[derive(Reflect)]` against every shape it claims to support.
//!
//! Lives here rather than in `orrin-macros` because the generated code names
//! `::orrin_registry`, and testing it from the macro crate would need a
//! dependency cycle.

use glam::Vec3;
use orrin_registry::{Reflect, Value};

#[derive(Reflect, Debug, PartialEq)]
struct Health {
    current: f32,
    max: f32,
}

#[derive(Reflect, Debug, PartialEq)]
struct Label(String);

#[derive(Reflect, Debug, PartialEq)]
struct Marker;

#[derive(Reflect, Debug, PartialEq)]
struct Nested {
    health: Health,
    label: Label,
    waypoints: Vec<Vec3>,
}

#[derive(Reflect, Debug, PartialEq)]
enum Shape {
    Ball { radius: f32 },
    Cuboid { extents: Vec3, hollow: bool },
    None,
}

#[derive(Reflect, Debug, PartialEq)]
struct WithSkip {
    kept: f32,
    #[reflect(skip)]
    cache: Vec<f32>,
}

#[derive(Reflect, Debug, PartialEq)]
enum VariantWithSkip {
    Timed {
        seconds: f32,
        #[reflect(skip)]
        elapsed: f32,
    },
}

fn round_trip<T: Reflect + PartialEq + std::fmt::Debug>(value: T) -> Value {
    let encoded = value.to_value();
    assert_eq!(T::from_value(&encoded).unwrap(), value);
    encoded
}

/// An asset handle is a leaf like an entity id, so a component can hold one
/// with no hand-written conversion.
#[test]
fn an_asset_id_field_is_a_leaf() {
    #[derive(Reflect, Debug, PartialEq)]
    struct Spawner {
        prefab: orrin_registry::AssetId,
    }

    let spawner = Spawner {
        prefab: orrin_registry::AssetId::new(),
    };
    let value = spawner.to_value();
    assert_eq!(value.field("prefab"), Some(&Value::Asset(spawner.prefab)));
    assert_eq!(Spawner::from_value(&value).unwrap(), spawner);
}

#[test]
fn named_struct_fields_keep_declaration_order() {
    let encoded = round_trip(Health {
        current: 30.0,
        max: 100.0,
    });
    assert_eq!(
        encoded,
        Value::strukt([("current", Value::F32(30.0)), ("max", Value::F32(100.0))])
    );
}

#[test]
fn a_newtype_flattens_to_its_inner_value() {
    let encoded = round_trip(Label("hero".to_owned()));
    assert_eq!(encoded, Value::String("hero".to_owned()));
}

#[test]
fn a_unit_struct_is_an_empty_struct() {
    let encoded = round_trip(Marker);
    assert_eq!(encoded, Value::Struct(Vec::new()));
}

#[test]
fn nesting_composes() {
    let encoded = round_trip(Nested {
        health: Health {
            current: 1.0,
            max: 2.0,
        },
        label: Label("x".to_owned()),
        waypoints: vec![Vec3::ZERO, Vec3::ONE],
    });
    assert_eq!(encoded.field("label"), Some(&Value::String("x".to_owned())));
    assert_eq!(
        encoded.field("health").and_then(|h| h.field("max")),
        Some(&Value::F32(2.0))
    );
}

#[test]
fn enum_variants_carry_their_name_and_payload() {
    let encoded = round_trip(Shape::Cuboid {
        extents: Vec3::ONE,
        hollow: true,
    });
    assert_eq!(encoded.variant(), Some("Cuboid"));
    assert_eq!(encoded.field("hollow"), Some(&Value::Bool(true)));

    let unit = round_trip(Shape::None);
    assert_eq!(unit.variant(), Some("None"));
    assert_eq!(unit.field("anything"), None);

    round_trip(Shape::Ball { radius: 2.0 });
}

#[test]
fn an_unknown_variant_lists_the_ones_that_exist() {
    let stale = Value::enumeration("Capsule", [("radius", Value::F32(1.0))]);
    let err = Shape::from_value(&stale).unwrap_err();
    assert_eq!(
        err.to_string(),
        "expected one of: Ball, Cuboid, None, found `Capsule`"
    );
}

#[test]
fn a_non_enum_value_is_rejected_before_the_variant_lookup() {
    let err = Shape::from_value(&Value::F32(1.0)).unwrap_err();
    assert_eq!(err.expected, "enum");
    assert_eq!(err.found, "f32");
}

#[test]
fn skipped_fields_are_absent_and_come_back_defaulted() {
    let encoded = WithSkip {
        kept: 5.0,
        cache: vec![1.0, 2.0],
    }
    .to_value();
    assert_eq!(encoded, Value::strukt([("kept", Value::F32(5.0))]));

    let decoded = WithSkip::from_value(&encoded).unwrap();
    assert_eq!(decoded.kept, 5.0);
    assert!(decoded.cache.is_empty());
}

#[test]
fn skipped_variant_fields_behave_the_same() {
    let encoded = VariantWithSkip::Timed {
        seconds: 3.0,
        elapsed: 1.25,
    }
    .to_value();
    assert_eq!(encoded.field("elapsed"), None);

    let VariantWithSkip::Timed { seconds, elapsed } =
        VariantWithSkip::from_value(&encoded).unwrap();
    assert_eq!(seconds, 3.0);
    assert_eq!(elapsed, 0.0);
}

#[test]
fn a_missing_field_names_itself() {
    let err = Health::from_value(&Value::strukt([("current", Value::F32(1.0))])).unwrap_err();
    assert_eq!(
        err.to_string(),
        "field `max`: expected a value, found nothing"
    );
}

#[test]
fn a_nested_failure_reports_the_full_path() {
    let broken = Value::strukt([
        (
            "health",
            Value::strukt([("current", Value::F32(1.0)), ("max", Value::Bool(true))]),
        ),
        ("label", Value::String("x".to_owned())),
        ("waypoints", Value::List(Vec::new())),
    ]);
    let err = Nested::from_value(&broken).unwrap_err();
    assert_eq!(err.path.to_string(), "health.max");
}

/// A component that grew two fields after scenes were already saved against it:
/// one whose old meaning is the type's own default, and one whose old meaning is
/// a specific value the `Default` impl cannot supply.
#[derive(Reflect, Debug, PartialEq)]
struct Grown {
    original: f32,
    #[reflect(default)]
    added: f32,
    #[reflect(default = true)]
    added_on: bool,
}

/// The whole point of `default`: a document written before the field existed
/// still loads, and loads as whatever the field's absence used to mean. Without
/// it the entity fails outright, which is the difference between an engine that
/// can add a field to a shipped component and one that cannot.
#[test]
fn a_defaulted_field_survives_a_document_that_predates_it() {
    let old = Value::strukt([("original", Value::F32(2.0))]);
    assert_eq!(
        Grown::from_value(&old),
        Ok(Grown {
            original: 2.0,
            added: 0.0,
            added_on: true,
        })
    );
}

/// It is only a fallback for *absence*. A field that is present and of the wrong
/// type is a broken document rather than an old one, and quietly substituting a
/// default there would hide the break.
#[test]
fn a_defaulted_field_still_rejects_a_wrong_type() {
    let broken = Value::strukt([
        ("original", Value::F32(2.0)),
        ("added", Value::String("nope".to_owned())),
    ]);
    let err = Grown::from_value(&broken).unwrap_err();
    assert_eq!(err.path.to_string(), "added");
}

/// And it is still written on save, so the file round-trips and the next reader
/// does not need the fallback at all.
#[test]
fn a_defaulted_field_is_still_written() {
    let grown = Grown {
        original: 1.0,
        added: 3.0,
        added_on: false,
    };
    assert_eq!(Grown::from_value(&grown.to_value()), Ok(grown));
}

#[derive(Reflect, Debug, Default, PartialEq)]
enum Quality {
    #[default]
    Low,
    High,
}

#[derive(Reflect, Debug, Default, PartialEq)]
enum Pass {
    #[default]
    Off,
    On {
        quality: Quality,
    },
}

#[derive(Reflect, Debug, Default, PartialEq)]
struct Settings {
    quality: Quality,
    passes: Vec<Pass>,
}

/// The inspector's enum picker reads the alternatives through the registry and
/// writes a choice back as the component's whole value, so both halves are
/// what it depends on: the table reaches an enum nested in a list and in a
/// variant's field, and a variant set by name in the value reads back as it.
#[test]
fn a_registered_components_enums_list_their_variants_and_take_one_by_name() {
    use orrin_registry::{ComponentId, PathSegment, Registry, Variant};

    let mut registry = Registry::new();
    registry.register::<Settings>(ComponentId::new("test.settings"), "Settings");
    let settings = registry.get(&ComponentId::new("test.settings")).unwrap();
    let mut world = orrin_ecs::World::new();
    let entity = world.spawn();
    let _ = world.insert(
        entity,
        Settings {
            quality: Quality::Low,
            passes: vec![
                Pass::Off,
                Pass::On {
                    quality: Quality::Low,
                },
            ],
        },
    );
    let value = settings.read(&world, entity).unwrap();

    let field = |name: &str| PathSegment::Field(name.to_owned());
    let quality = [
        Variant {
            name: "Low",
            unit: true,
        },
        Variant {
            name: "High",
            unit: true,
        },
    ];
    let pass = [
        Variant {
            name: "Off",
            unit: true,
        },
        Variant {
            name: "On",
            unit: false,
        },
    ];
    assert_eq!(
        settings.variants(&value, &[field("quality")]),
        Some(&quality[..])
    );
    let first = [field("passes"), PathSegment::Index(0)];
    assert_eq!(settings.variants(&value, &first), Some(&pass[..]));
    let nested = [field("passes"), PathSegment::Index(1), field("quality")];
    assert_eq!(settings.variants(&value, &nested), Some(&quality[..]));
    // `Off` has no `quality`, so the path leads nowhere.
    let absent = [field("passes"), PathSegment::Index(0), field("quality")];
    assert_eq!(settings.variants(&value, &absent), None);
    assert_eq!(settings.variants(&value, &[field("passes")]), None);

    let mut chosen = value.clone();
    *chosen.field_mut("quality").unwrap() = Value::enumeration("High", []);
    settings.write(&mut world, entity, &chosen).unwrap();
    assert_eq!(
        world.get::<Settings>(entity).unwrap().quality,
        Quality::High
    );
    assert_eq!(settings.read(&world, entity), Some(chosen));
}
