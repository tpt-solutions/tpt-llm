//! Shape errors must be rejected at compile time. Each file in `ui/` must fail to build.

#[test]
fn shape_errors_do_not_compile() {
    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/ui/*.rs");
}
