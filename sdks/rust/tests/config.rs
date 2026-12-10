//! Configuration precedence: args > explicit profile > env > default profile > default.
//! One test function, because it mutates process-wide environment variables.

use grad::config::{self, ConfigFile, ConfigInputs, Profile, Source};
use grad::{Client, Error};
use std::path::PathBuf;

fn write_config(path: &std::path::Path, profiles: &[(&str, &str, &str)]) {
    let mut cfg = ConfigFile::default();
    for (name, url, key) in profiles {
        cfg.profiles.insert(
            name.to_string(),
            Profile {
                base_url: Some(url.to_string()),
                api_key: Some(key.to_string()),
                ..Default::default()
            },
        );
    }
    cfg.save(path).unwrap();
}

#[test]
fn precedence_and_file_handling() {
    let base = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("grad-sdk-config-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let path = base.join("nested").join("gradiated").join("config.json");
    write_config(
        &path,
        &[
            ("default", "https://api.gradiated.com", "grad_file_default"),
            ("local", "http://127.0.0.1:18787/", "grad_file_local"),
        ],
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config file is private");
        let dmode = std::fs::metadata(path.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dmode, 0o700);
    }
    let inputs = |base_url: Option<&str>, key: Option<&str>, profile: Option<&str>| ConfigInputs {
        base_url: base_url.map(str::to_string),
        api_key: key.map(str::to_string),
        profile: profile.map(str::to_string),
        config_path: Some(path.clone()),
        ignore_env: false,
        ignore_file: false,
    };
    for v in [
        "GRADIATED_API_KEY",
        "GRAD_API_KEY",
        "GRADIATED_BASE_URL",
        "GRADIATED_PROFILE",
    ] {
        std::env::remove_var(v);
    }

    // File default profile.
    let r = config::resolve(&inputs(None, None, None)).unwrap();
    assert_eq!(r.base_url, "https://api.gradiated.com");
    assert_eq!(r.api_key.as_deref(), Some("grad_file_default"));
    assert_eq!(r.api_key_source, Source::Profile("default".into()));

    // Env beats the default profile.
    std::env::set_var("GRADIATED_API_KEY", "grad_env");
    std::env::set_var("GRADIATED_BASE_URL", "http://env.example:1");
    let r = config::resolve(&inputs(None, None, None)).unwrap();
    assert_eq!(r.base_url, "http://env.example:1");
    assert_eq!(r.base_url_source, Source::Environment);
    assert_eq!(r.api_key.as_deref(), Some("grad_env"));

    // Arguments beat env.
    let r = config::resolve(&inputs(Some("http://arg:2"), Some("grad_arg"), None)).unwrap();
    assert_eq!(
        (r.base_url.as_str(), r.api_key.as_deref()),
        ("http://arg:2", Some("grad_arg"))
    );
    assert_eq!(r.api_key_source, Source::Argument);

    // An explicitly selected profile beats env (flag or GRADIATED_PROFILE).
    let r = config::resolve(&inputs(None, None, Some("local"))).unwrap();
    assert_eq!(r.base_url, "http://127.0.0.1:18787");
    assert_eq!(r.api_key.as_deref(), Some("grad_file_local"));
    std::env::set_var("GRADIATED_PROFILE", "local");
    let r = config::resolve(&inputs(None, None, None)).unwrap();
    assert_eq!(r.profile, "local");
    assert_eq!(r.api_key.as_deref(), Some("grad_file_local"));
    std::env::remove_var("GRADIATED_PROFILE");

    // A saved key is never sent to a different server.
    std::env::remove_var("GRADIATED_API_KEY");
    let r = config::resolve(&inputs(Some("http://elsewhere:9"), None, None)).unwrap();
    assert_eq!(r.api_key, None);
    assert!(r.note.as_deref().unwrap().contains("belongs to"));
    let r = config::resolve(&inputs(Some("http://127.0.0.1:18787"), None, Some("local"))).unwrap();
    assert_eq!(
        r.api_key.as_deref(),
        Some("grad_file_local"),
        "same server, trailing slash ignored"
    );
    std::env::remove_var("GRADIATED_BASE_URL");

    // Unknown explicit profile is an error that says how to create it.
    let e = config::resolve(&inputs(None, None, Some("staging"))).unwrap_err();
    assert!(
        e.to_string().contains("grad login --profile staging"),
        "{}",
        e
    );

    // Client::new() reads the env; Client::with_* override it.
    std::env::set_var("GRADIATED_API_KEY", "grad_env2");
    std::env::set_var("GRADIATED_BASE_URL", "http://127.0.0.1:65000");
    std::env::set_var("XDG_CONFIG_HOME", base.join("empty-xdg"));
    let c = Client::new();
    assert_eq!(c.base_url(), "http://127.0.0.1:65000");
    assert!(c.has_api_key());
    let c = Client::new().with_api_key("grad_explicit");
    assert_eq!(c.resolved_config().api_key_source, Source::Argument);

    // Without anything: Cloud default, no key.
    for v in ["GRADIATED_API_KEY", "GRADIATED_BASE_URL"] {
        std::env::remove_var(v);
    }
    let c = Client::new();
    assert_eq!(c.base_url(), "https://api.gradiated.com");
    assert!(!c.has_api_key());

    // The default path follows XDG_CONFIG_HOME.
    std::env::set_var("XDG_CONFIG_HOME", &base);
    assert_eq!(
        ConfigFile::default_path().unwrap(),
        base.join("gradiated").join("config.json")
    );

    // Malformed file: a config error naming the file, deferred by Client::new().
    std::fs::create_dir_all(base.join("gradiated")).unwrap();
    std::fs::write(base.join("gradiated").join("config.json"), "{not json").unwrap();
    let e = Client::builder().build().unwrap_err();
    assert!(matches!(e, Error::Config(_)));
    assert!(e.to_string().contains("config.json"), "{}", e);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = rt.block_on(Client::new().models().list()).unwrap_err();
    assert!(matches!(e, Error::Config(_)));
    // An empty file is an empty config.
    std::fs::write(base.join("gradiated").join("config.json"), "").unwrap();
    assert!(Client::builder().build().is_ok());

    // Round trip keeps unknown fields.
    std::fs::write(
        base.join("gradiated").join("config.json"),
        r#"{"profiles": {"local": {"base_url": "http://x:1", "api_key": "k", "trainer_key": "t"}}, "version": 1}"#,
    )
    .unwrap();
    let cfg = ConfigFile::load(&base.join("gradiated").join("config.json")).unwrap();
    assert_eq!(cfg.profiles["local"].extra["trainer_key"], "t");
    assert!(!format!("{:?}", cfg).contains("\"k\""));
    cfg.save(&base.join("gradiated").join("config.json"))
        .unwrap();
    let raw = std::fs::read_to_string(base.join("gradiated").join("config.json")).unwrap();
    assert!(raw.contains("trainer_key") && raw.contains("\"version\": 1"));

    // OAuth profile fields (the grad CLI's login) round-trip and Debug redacts
    // them, but the SDK never sends them: API keys only.
    let mut oauth_cfg = ConfigFile::default();
    oauth_cfg.profiles.insert(
        "cloud".into(),
        Profile {
            base_url: Some("https://api.gradiated.com".into()),
            api_key: None,
            access_token: Some("eyJ_oauth_access_secret".into()),
            refresh_token: Some("rt_oauth_refresh_secret".into()),
            expires_at: Some("2099-01-01T00:00:00Z".into()),
            token_endpoint: Some("https://api.gradiated.com/oauth/token".into()),
            revocation_endpoint: Some("https://api.gradiated.com/oauth/revoke".into()),
            oauth_client_id: Some("grad-cli".into()),
            oauth_resource: Some("https://api.gradiated.com".into()),
            oauth_scope: Some("training offline_access".into()),
            oauth_session_id: Some("sess_oauth_test".into()),
            extra: Default::default(),
        },
    );
    let oauth_path = base.join("gradiated").join("oauth-config.json");
    oauth_cfg.save(&oauth_path).unwrap();
    let loaded = ConfigFile::load(&oauth_path).unwrap();
    assert_eq!(loaded, oauth_cfg);
    let dbg = format!("{:?}", loaded);
    assert!(!dbg.contains("eyJ_oauth_access_secret"), "{dbg}");
    assert!(!dbg.contains("rt_oauth_refresh_secret"), "{dbg}");

    let oauth_inputs = |base_url: Option<&str>, key: Option<&str>| ConfigInputs {
        base_url: base_url.map(str::to_string),
        api_key: key.map(str::to_string),
        profile: Some("cloud".into()),
        config_path: Some(oauth_path.clone()),
        ignore_env: false,
        ignore_file: false,
    };
    let r = config::resolve(&oauth_inputs(None, None)).unwrap();
    assert_eq!(r.api_key, None, "an OAuth-only profile has no API key");
    assert_eq!(r.api_key_source, Source::Unset);
    let r = config::resolve(&oauth_inputs(Some("https://other.example"), None)).unwrap();
    assert_eq!(r.api_key, None);

    // GRAD_API_KEY works with an OAuth-only profile.
    std::env::set_var("GRAD_API_KEY", "grad_alt_env_key");
    let r = config::resolve(&oauth_inputs(None, None)).unwrap();
    assert_eq!(r.api_key.as_deref(), Some("grad_alt_env_key"));
    assert_eq!(r.api_key_source, Source::Environment);

    // GRADIATED_API_KEY beats GRAD_API_KEY.
    std::env::set_var("GRADIATED_API_KEY", "grad_primary_env_key");
    let r = config::resolve(&oauth_inputs(None, None)).unwrap();
    assert_eq!(r.api_key.as_deref(), Some("grad_primary_env_key"));
    assert_eq!(r.api_key_source, Source::Environment);

    // Explicit argument beats everything.
    let r = config::resolve(&oauth_inputs(None, Some("grad_explicit_arg"))).unwrap();
    assert_eq!(r.api_key.as_deref(), Some("grad_explicit_arg"));
    assert_eq!(r.api_key_source, Source::Argument);

    std::env::remove_var("GRADIATED_API_KEY");
    std::env::remove_var("GRAD_API_KEY");
    std::env::remove_var("XDG_CONFIG_HOME");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_login_token_passed_as_an_api_key_is_refused() {
    for token in ["grada_eyJhbGciOi.x.y", "gradr_0123456789abcdef"] {
        let err = grad::Client::builder()
            .ignore_env(true)
            .ignore_config_file(true)
            .base_url("https://grad.example.invalid")
            .api_key(token)
            .build();
        let Err(err) = err else {
            panic!("a login token was accepted as an API key");
        };
        let text = err.to_string();
        assert!(text.contains("not an API key"), "{text}");
        assert!(!text.contains(&token[6..]), "{text}");
    }
    // The CLI's own login goes through cli_login_token.
    assert!(grad::Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url("https://grad.example.invalid")
        .cli_login_token("grada_eyJhbGciOi.x.y")
        .build()
        .is_ok());
}
