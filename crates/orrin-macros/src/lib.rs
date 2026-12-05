//! `#[derive(Reflect)]` — generates a type's conversion to and from
//! `orrin_registry::Value`, and the variants of each enum inside it.
//!
//! Re-exported from `orrin-registry`; use it from there rather than depending
//! on this crate directly. Generated code is fully path-qualified, so no import
//! beyond the derive itself is needed at the use site.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{Attribute, Data, DataEnum, DataStruct, DeriveInput, Fields, parse_macro_input};

/// Derive `Reflect` for a struct or enum whose fields are all `Reflect`.
///
/// Supported shapes: named structs, newtype structs (which flatten to their
/// inner value), unit structs, and enums with named-field or unit variants.
/// Tuple structs with more than one field and tuple variants are rejected —
/// positional names in a scene file are a migration hazard, and `Value` has no
/// representation for them.
///
/// `#[reflect(skip)]` on a field leaves it out of the value entirely; it is
/// restored with `Default::default()`, so a skipped field's type must be
/// `Default`. This is the Rust counterpart of C#'s `[Transient]`.
///
/// `#[reflect(default)]` (or `#[reflect(default = <expr>)]`) keeps the field in
/// the value but makes reading it tolerate absence, falling back to
/// `Default::default()` or to the given expression. This is how a component
/// grows a field without orphaning every scene saved before it existed: without
/// it, `from_value` reports a missing field and the whole entity fails to load.
/// Use it for a field added after the fact and never for one that has always
/// been there, where absence really does mean the document is wrong.
///
/// A type whose constructor establishes an invariant its fields do not must
/// *not* use this derive — the generated `from_value` assigns fields directly
/// and would happily build an instance the constructor would have rejected.
/// `Spin` is the engine's example.
///
/// An enum lists its variants, in declaration order, as a static table that
/// `variants` returns; a struct and an enum with fields pass the question on to
/// the field a path names, so a component answers for every enum nested in it.
#[proc_macro_derive(Reflect, attributes(reflect))]
pub fn derive_reflect(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream2> {
    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let (to_body, from_body, variants) = match &input.data {
        Data::Struct(data) => struct_bodies(data)?,
        Data::Enum(data) => enum_bodies(data)?,
        Data::Union(_) => {
            return Err(syn::Error::new_spanned(
                name,
                "Reflect cannot be derived for a union",
            ));
        }
    };

    Ok(quote! {
        impl #impl_generics ::orrin_registry::Reflect for #name #ty_generics #where_clause {
            fn to_value(&self) -> ::orrin_registry::Value {
                #to_body
            }

            fn from_value(
                value: &::orrin_registry::Value,
            ) -> ::core::result::Result<Self, ::orrin_registry::ValueError> {
                #from_body
            }

            #variants
        }
    })
}

/// `to_value`'s body, `from_value`'s, and a whole `variants` where the type
/// has one to say anything in.
type Bodies = (TokenStream2, TokenStream2, Option<TokenStream2>);

/// `Reflect::variants` that answers `own` for an empty path and otherwise
/// passes the rest on through the arm `selector` matches, each arm reading
/// `inner` and `rest`.
fn variants_fn(selector: TokenStream2, arms: &[TokenStream2], own: TokenStream2) -> TokenStream2 {
    quote! {
        fn variants(
            value: &::orrin_registry::Value,
            path: &[::orrin_registry::PathSegment],
        ) -> ::core::option::Option<&'static [::orrin_registry::Variant]> {
            match path.split_first() {
                ::core::option::Option::None => #own,
                ::core::option::Option::Some((
                    ::orrin_registry::PathSegment::Field(field),
                    rest,
                )) => {
                    let inner = value.field(field)?;
                    match #selector {
                        #(#arms,)*
                        _ => ::core::option::Option::None,
                    }
                }
                ::core::option::Option::Some(_) => ::core::option::Option::None,
            }
        }
    }
}

fn struct_bodies(data: &DataStruct) -> syn::Result<Bodies> {
    match &data.fields {
        Fields::Named(fields) => {
            let mut entries = Vec::new();
            let mut inits = Vec::new();
            let mut arms = Vec::new();

            for field in &fields.named {
                let ident = field.ident.as_ref().expect("named field");
                let key = ident.to_string();
                let options = field_options(&field.attrs)?;
                if options.skip {
                    inits.push(quote! { #ident: ::core::default::Default::default() });
                } else {
                    let ty = &field.ty;
                    arms.push(quote! {
                        #key => <#ty as ::orrin_registry::Reflect>::variants(inner, rest)
                    });
                    entries.push(quote! {
                        (
                            ::std::string::String::from(#key),
                            ::orrin_registry::Reflect::to_value(&self.#ident),
                        )
                    });
                    let read = options.read(&key);
                    inits.push(quote! { #ident: #read });
                }
            }

            // Nothing to read means `value` goes untouched, and the generated
            // code would warn about it.
            let unused = entries.is_empty().then(|| quote! { let _ = value; });
            let variants = (!arms.is_empty()).then(|| {
                variants_fn(
                    quote! { field.as_str() },
                    &arms,
                    quote! { ::core::option::Option::None },
                )
            });

            Ok((
                quote! { ::orrin_registry::Value::Struct(::std::vec![#(#entries),*]) },
                quote! {
                    #unused
                    ::core::result::Result::Ok(Self { #(#inits),* })
                },
                variants,
            ))
        }

        // A newtype has no field name worth writing, so it flattens: `Name` is
        // a string in the file, not a struct wrapping one. Field paths gain no
        // meaningless `.0` level either.
        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => {
            let field = &fields.unnamed[0];
            // A newtype flattens, so there is no named field for either option
            // to attach to: `skip` would discard the whole value, and `default`
            // would need an absent field to notice, which a flattened value
            // does not have.
            let options = field_options(&field.attrs)?;
            if options.skip || options.default.is_some() {
                return Err(syn::Error::new_spanned(
                    field,
                    "`skip` and `default` have no meaning on a newtype's only \
                     field — it flattens to the value itself",
                ));
            }
            let ty = &field.ty;
            Ok((
                quote! { ::orrin_registry::Reflect::to_value(&self.0) },
                quote! {
                    <#ty as ::orrin_registry::Reflect>::from_value(value).map(Self)
                },
                Some(quote! {
                    fn variants(
                        value: &::orrin_registry::Value,
                        path: &[::orrin_registry::PathSegment],
                    ) -> ::core::option::Option<&'static [::orrin_registry::Variant]> {
                        <#ty as ::orrin_registry::Reflect>::variants(value, path)
                    }
                }),
            ))
        }

        Fields::Unnamed(fields) => Err(syn::Error::new_spanned(
            fields,
            "Reflect supports newtype tuple structs only — give the fields names, \
             since positional keys in a scene file cannot survive a reordering",
        )),

        Fields::Unit => Ok((
            quote! { ::orrin_registry::Value::Struct(::std::vec::Vec::new()) },
            quote! {
                let _ = value;
                ::core::result::Result::Ok(Self)
            },
            None,
        )),
    }
}

fn enum_bodies(data: &DataEnum) -> syn::Result<Bodies> {
    let mut to_arms = Vec::new();
    let mut from_arms = Vec::new();
    let mut names = Vec::new();
    let mut listed = Vec::new();
    let mut arms = Vec::new();

    for variant in &data.variants {
        let ident = &variant.ident;
        let key = ident.to_string();
        names.push(key.clone());
        let unit = matches!(variant.fields, Fields::Unit);
        listed.push(quote! {
            ::orrin_registry::Variant { name: #key, unit: #unit }
        });

        match &variant.fields {
            Fields::Named(fields) => {
                let mut bindings = Vec::new();
                let mut entries = Vec::new();
                let mut inits = Vec::new();

                for field in &fields.named {
                    let field_ident = field.ident.as_ref().expect("named field");
                    let field_key = field_ident.to_string();
                    let options = field_options(&field.attrs)?;
                    if options.skip {
                        bindings.push(quote! { #field_ident: _ });
                        inits.push(quote! { #field_ident: ::core::default::Default::default() });
                    } else {
                        let ty = &field.ty;
                        arms.push(quote! {
                            (#key, #field_key) => <#ty as ::orrin_registry::Reflect>::variants(inner, rest)
                        });
                        bindings.push(quote! { #field_ident });
                        entries.push(quote! {
                            (
                                ::std::string::String::from(#field_key),
                                ::orrin_registry::Reflect::to_value(#field_ident),
                            )
                        });
                        let read = options.read(&field_key);
                        inits.push(quote! { #field_ident: #read });
                    }
                }

                to_arms.push(quote! {
                    Self::#ident { #(#bindings),* } => ::orrin_registry::Value::Enum {
                        variant: ::std::string::String::from(#key),
                        fields: ::std::vec![#(#entries),*],
                    }
                });
                from_arms.push(quote! {
                    #key => ::core::result::Result::Ok(Self::#ident { #(#inits),* })
                });
            }

            Fields::Unit => {
                to_arms.push(quote! {
                    Self::#ident => ::orrin_registry::Value::Enum {
                        variant: ::std::string::String::from(#key),
                        fields: ::std::vec::Vec::new(),
                    }
                });
                from_arms.push(quote! {
                    #key => ::core::result::Result::Ok(Self::#ident)
                });
            }

            Fields::Unnamed(fields) => {
                return Err(syn::Error::new_spanned(
                    fields,
                    "Reflect supports named-field and unit variants only — give the \
                     fields names, since positional keys in a scene file cannot \
                     survive a reordering",
                ));
            }
        }
    }

    // Listed in the error so a scene naming a renamed variant says what the
    // type does have. Built here because the variant set is known at expansion.
    let expected = format!("one of: {}", names.join(", "));

    let own = quote! { ::core::option::Option::Some(&[#(#listed),*]) };
    let variants = if arms.is_empty() {
        quote! {
            fn variants(
                value: &::orrin_registry::Value,
                path: &[::orrin_registry::PathSegment],
            ) -> ::core::option::Option<&'static [::orrin_registry::Variant]> {
                let _ = value;
                if !path.is_empty() {
                    return ::core::option::Option::None;
                }
                #own
            }
        }
    } else {
        variants_fn(quote! { (value.variant()?, field.as_str()) }, &arms, own)
    };

    Ok((
        quote! {
            match self {
                #(#to_arms),*
            }
        },
        quote! {
            let ::core::option::Option::Some(variant) = value.variant() else {
                return ::core::result::Result::Err(
                    ::orrin_registry::ValueError::mismatch("enum", value),
                );
            };
            match variant {
                #(#from_arms,)*
                other => ::core::result::Result::Err(
                    ::orrin_registry::ValueError::unknown_variant(#expected, other),
                ),
            }
        },
        Some(variants),
    ))
}

/// What `#[reflect(..)]` said about one field.
#[derive(Default)]
struct FieldOptions {
    skip: bool,
    /// `Some(None)` for a bare `default`, `Some(Some(expr))` for `default = ..`.
    default: Option<Option<syn::Expr>>,
}

impl FieldOptions {
    /// The expression that reads this field out of a `Value`.
    fn read(&self, key: &str) -> TokenStream2 {
        match &self.default {
            None => quote! { ::orrin_registry::take(value, #key)? },
            Some(None) => quote! {
                ::orrin_registry::take_or(value, #key, ::core::default::Default::default())?
            },
            Some(Some(fallback)) => {
                quote! { ::orrin_registry::take_or(value, #key, #fallback)? }
            }
        }
    }
}

fn field_options(attrs: &[Attribute]) -> syn::Result<FieldOptions> {
    let mut options = FieldOptions::default();
    for attr in attrs {
        if !attr.path().is_ident("reflect") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                options.skip = true;
                Ok(())
            } else if meta.path.is_ident("default") {
                // `default` alone or `default = <expr>`; the `=` is what tells
                // them apart, and a bare one is only useful where the type's
                // own `Default` is the value the old documents implied.
                options.default = Some(match meta.input.peek(syn::Token![=]) {
                    true => Some(meta.value()?.parse()?),
                    false => None,
                });
                Ok(())
            } else {
                Err(meta.error("unrecognized `reflect` option; expected `skip` or `default`"))
            }
        })?;
    }
    if options.skip && options.default.is_some() {
        return Err(syn::Error::new_spanned(
            attrs.first(),
            "`skip` and `default` are the same instruction for a field that is \
             never written; use one",
        ));
    }
    Ok(options)
}
