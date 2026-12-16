use super::*;

#[test]
fn configured_origin_requires_a_single_https_authority() {
    for invalid in [
        "http://game.test",
        "https://",
        "https://game.test/path",
        "https://user@game.test",
        "https://user:pass@game.test",
        "https://game.test?q=1",
        "https://game.test#hash",
        "https:///game.test",
    ] {
        assert!(validated_origin(invalid).is_err(), "{invalid}");
    }
    assert_eq!(
        validated_origin("https://game.test:8080/").unwrap(),
        ("https://game.test:8080".into(), "game.test:8080".into())
    );
}

#[tokio::test]
async fn every_unlisted_path_needs_a_session() {
    let site = TestSite::new().await;
    for path in [
        "/connect",
        "/flip",
        "/positions",
        "/profit",
        "/market",
        "/quality",
        "/items/1",
        "/flip/section/buy",
        "/flip/stream",
        CURSOR,
        "/static/connect.js",
        "/static/htmx.min.js",
        "/static/next-steps.js",
        "/openapi.json",
        "/any-new-route",
    ] {
        let result = site.get(path, &[]).await;
        assert!(matches!(result.code, 303 | 401), "{path}");
        assert_eq!(result.headers[header::CACHE_CONTROL], "private, no-store");
        assert_eq!(result.headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(result.headers[header::X_FRAME_OPTIONS], "DENY");
    }
    let fragment = site
        .get(
            "/flip/section/sell",
            &[("hx-request", "true"), ("accept", "text/html")],
        )
        .await;
    assert_eq!(fragment.code, 401);
    assert!(!fragment.headers.contains_key(header::LOCATION));
    assert_eq!(
        site.get("/flip", &[("accept", "text/html")]).await.headers[header::LOCATION],
        "/access"
    );
    assert!(!accounts::visitors_dir(&site.ctx().cfg).exists());
    for headers in [
        vec![("host", "evil.test")],
        vec![("host", HOST), ("host", HOST)],
    ] {
        assert_eq!(site.get("/access", &headers).await.code, 400);
    }
    let conn = db::market_connection(&site.ctx().cfg, false).unwrap();
    ge_store::market::set_poll_state(&conn, "latest", None, Some("local diagnostic"), None)
        .unwrap();
    let health = site.get("/healthz", &[("host", "localhost")]).await;
    assert_eq!(health.code, 503);
    assert_eq!(health.json()["checks"]["latest"], false);
    assert!(health.text().contains("last_ok_age_s"));
    assert!(!health.text().contains("last_error") && !health.text().contains("local diagnostic"));
    site.shutdown().await;
}

#[tokio::test]
async fn welcome_and_account_screens_and_only_the_required_files() {
    let site = TestSite::new().await;
    let home = site.get("/", &[]).await;
    assert_eq!(home.code, 200);
    for marker in [
        "content=\"https://game.test/\"",
        "content=\"https://game.test/static/share.png\"",
        "summary_large_image",
        "GE Bridge",
        "href=\"/access\"",
        "href=\"/access?pair\"",
        "Example, not live prices",
        "<link rel=\"canonical\" href=\"https://game.test/\">",
    ] {
        assert!(home.text().contains(marker), "{marker}");
    }
    assert!(!home.text().contains("noindex"));
    let ld = home
        .text()
        .split("<script type=\"application/ld+json\">")
        .nth(1)
        .and_then(|rest| rest.split("</script>").next())
        .unwrap()
        .to_owned();
    let ld: serde_json::Value = serde_json::from_str(&ld).unwrap();
    assert_eq!(ld["@type"], "WebApplication");
    assert_eq!(ld["url"], "https://game.test/");
    assert!(ld["description"].as_str().unwrap().contains("OSRS"));
    assert!(home.text().contains(&format!(
        "renews its {}-day sign-in",
        DEVICE_SECONDS / 86400
    )));
    assert!(!home.text().contains("/static/htmx.min.js"));
    for (path, name) in [
        ("/static/favicon.svg", "favicon.svg"),
        ("/static/icon-32.png", "icon-32.png"),
        ("/static/icon-180.png", "icon-180.png"),
        ("/static/icon-192.png", "icon-192.png"),
        ("/static/icon-512.png", "icon-512.png"),
        ("/static/share.png", "share.png"),
        ("/static/manifest.webmanifest", "manifest.webmanifest"),
        ("/favicon.ico", "icon-32.png"),
        ("/static/account-access.js", "account-access.js"),
    ] {
        let file = site.get(path, &[]).await;
        let (mime, bytes) = crate::templates::asset(name).unwrap();
        assert_eq!(file.code, 200, "{path}");
        assert_eq!(file.headers[header::CONTENT_TYPE], mime);
        assert_eq!(&file.body[..], bytes);
    }
    for path in ["/", "/static/share.png", "/access"] {
        let mut head = request(path, &[], None);
        *head.method_mut() = Method::HEAD;
        let response = reply(&site.router, head).await;
        assert_eq!(response.code, 200);
        assert!(response.body.is_empty());
    }
    let page = site.get("/access", &[]).await;
    assert_eq!(page.code, 200);
    assert_eq!(page.headers[header::REFERRER_POLICY], "no-referrer");
    assert!(
        page.text()
            .contains("<meta name=\"robots\" content=\"noindex\">")
    );
    assert!(!page.text().contains("id=\"delete-account\""));
    for id in "signup choose-folder link-folder folder folder-list found-text continue view-advice folder-help returning secret secret-copy game-note owner-claim message".split_whitespace(){
        assert!(page.text().contains(&format!("id=\"{id}\"")),"{id}");
    }
    assert!(!accounts::visitors_dir(&site.ctx().cfg).exists());
    let guest = site.player("a", false);
    let redirect = site.get("/", &guest.headers()).await;
    assert_eq!(redirect.code, 303);
    assert_eq!(redirect.headers[header::LOCATION], "/flip");
    let linked = site.get("/access", &guest.headers()).await;
    assert!(
        linked
            .text()
            .contains("<a href=\"/access\" aria-current=\"page\">")
    );
    for issue in ["pair", "recovery", "collector"] {
        assert!(linked.text().contains(&format!("data-issue=\"{issue}\"")));
    }
    assert!(linked.text().contains("id=\"delete-account\""));
    let owner = site.player("b", true);
    assert!(
        !site
            .get("/access", &owner.headers())
            .await
            .text()
            .contains("id=\"delete-account\"")
    );
    site.shutdown().await;
}

#[tokio::test]
async fn invalid_owner_claims_never_enroll_a_visitor_or_consume_the_claim() {
    let site = TestSite::new().await;
    let claim = site.ctx().registry.owner_claim(NOW).unwrap();
    let digest = "a".repeat(64);
    let invalid = site
        .access("connect", "", json!({"digest":false,"owner_claim":true}))
        .await;
    assert_eq!(invalid.code, 400);
    assert_eq!(
        invalid.json()["error"],
        "Choose a GE Bridge account folder."
    );
    assert!(!accounts::visitors_dir(&site.ctx().cfg).exists());
    for value in [
        json!(true),
        json!(1),
        json!(-1.5),
        json!(["x"]),
        json!({"code":"x"}),
        json!("wrong"),
    ] {
        let response = site
            .access("connect", "", json!({"digest":digest,"owner_claim":value}))
            .await;
        assert_eq!(response.code, 403);
        assert_eq!(
            response.json()["error"],
            "The owner setup link is invalid or has expired."
        );
        assert!(!response.headers.contains_key(header::SET_COOKIE));
        assert!(!accounts::visitors_dir(&site.ctx().cfg).exists());
    }
    let owner = site
        .access("connect", "", json!({"digest":digest,"owner_claim":claim}))
        .await;
    assert_eq!(owner.code, 200);
    assert_eq!(
        site.ctx()
            .registry
            .device(owner.token(), NOW)
            .unwrap()
            .as_deref(),
        Some("default")
    );

    // An empty claim is ordinary visitor enrollment. Reconnecting with the same
    // folder and device must not enroll another account or issue new credentials.
    let guest = site
        .access(
            "connect",
            "",
            json!({"digest":"b".repeat(64),"owner_claim":null}),
        )
        .await;
    assert_eq!(guest.code, 200);
    for value in [
        json!(""),
        json!(false),
        json!(0),
        json!(0.0),
        json!([]),
        json!({}),
    ] {
        let response = site
            .access(
                "connect",
                guest.token(),
                json!({"digest":"b".repeat(64),"owner_claim":value}),
            )
            .await;
        assert_eq!(response.code, 200);
        assert_eq!(response.json(), json!({}));
        assert!(!response.headers.contains_key(header::SET_COOKIE));
    }
    site.shutdown().await;
}

#[tokio::test]
async fn same_origin_access_and_credential_lifetimes() {
    let site = TestSite::new().await;
    let data = json!({"digest":"1".repeat(64)});
    for headers in [
        vec![],
        vec![("origin", "https://other.test")],
        vec![("origin", ORIGIN), ("origin", ORIGIN)],
        vec![("origin", ORIGIN), ("sec-fetch-site", "cross-site")],
    ] {
        assert_eq!(
            site.post("/access/connect", &headers, data.clone())
                .await
                .code,
            403
        );
    }
    let invalid = request(
        "/access/connect",
        &[("origin", ORIGIN)],
        Some(Body::from("{}")),
    );
    assert_eq!(reply(&site.router, invalid).await.code, 415);
    assert_eq!(site.access("connect", "", json!([])).await.code, 400);
    let opened = site.access("connect", "", data.clone()).await;
    assert_eq!(opened.code, 200);
    let first = opened.token();
    assert!(!opened.text().contains(first));
    assert!(opened.json()["recovery"].is_string());
    let cookie = opened.headers[header::SET_COOKIE].to_str().unwrap();
    for part in [
        "HttpOnly",
        "Secure",
        "SameSite=strict",
        "Path=/",
        "Max-Age=7776000",
    ] {
        assert!(cookie.contains(part));
    }
    assert_eq!(site.access("check", first, data.clone()).await.code, 200);
    assert_eq!(
        site.access("check", first, json!({"digest":"2".repeat(64)}))
            .await
            .code,
        403
    );
    assert_eq!(site.access("connect", "", data.clone()).await.code, 403);
    let code = site.access("pair", first, json!({})).await.json()["pair"].clone();
    assert_eq!(
        site.access("redeem", first, json!({"code":code}))
            .await
            .code,
        409
    );
    let other = site.access("redeem", "", json!({"code":code})).await;
    assert_eq!(other.code, 200);
    assert_eq!(
        site.access("redeem", "", json!({"code":code})).await.code,
        403
    );
    assert_eq!(site.access("check", other.token(), data).await.code, 200);
    let bearer = site.access("collector", first, json!({})).await.json();
    let token = bearer["collector"].as_str().unwrap();
    assert!(site.ctx().registry.collector(token, NOW).unwrap().is_some());
    assert_eq!(
        site.access("revoke-collector", first, json!({})).await.code,
        200
    );
    assert!(site.ctx().registry.collector(token, NOW).unwrap().is_none());
    let code = opened.json()["recovery"].clone();
    let recovered = site.access("recover", "", json!({"code":code})).await;
    assert!(recovered.json()["recovery"].is_string());
    assert!(site.ctx().registry.device(first, NOW).unwrap().is_none());
    assert!(
        site.ctx()
            .registry
            .device(other.token(), NOW)
            .unwrap()
            .is_none()
    );
    let logout = site.access("logout", recovered.token(), json!({})).await;
    assert!(
        logout.headers[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Max-Age=0")
    );
    assert!(
        site.ctx()
            .registry
            .device(recovered.token(), NOW)
            .unwrap()
            .is_none()
    );
    site.shutdown().await;
}

#[tokio::test]
async fn renewal_is_once_per_day_including_private_routes() {
    let site = TestSite::new().await;
    let guest = site.player("b", false);
    for path in [CURSOR, "/access", "/", CURSOR] {
        assert!(
            !site
                .get(path, &guest.headers())
                .await
                .headers
                .contains_key(header::SET_COOKIE)
        );
        site.time.fetch_add(DEVICE_SECONDS - 1, Ordering::Relaxed);
        let renewed = site.get(path, &guest.headers()).await;
        assert!(matches!(renewed.code, 200 | 303));
        assert_eq!(renewed.token(), guest.token);
        assert!(
            !site
                .get(path, &guest.headers())
                .await
                .headers
                .contains_key(header::SET_COOKIE)
        );
    }
    site.time.fetch_add(DEVICE_SECONDS, Ordering::Relaxed);
    assert_eq!(site.get(CURSOR, &guest.headers()).await.code, 401);
    site.shutdown().await;
}

#[tokio::test]
async fn client_network_limit_uses_only_the_configured_gateway_header() {
    let site =
        TestSite::options(|cfg, _| cfg.client_address_header = Some("X-GE-Client".into())).await;
    for (i, key, status) in [
        (1, "2001:db8:1:2::1", 200),
        (2, "2001:db8:1:2::2", 200),
        (3, "2001:db8:1:2::3", 200),
        (4, "2001:db8:1:2::4", 429),
        (5, "unknown", 200),
        (6, "198.51.100.9", 200),
    ] {
        let response = site
            .post(
                "/access/connect",
                &[("origin", ORIGIN), ("x-ge-client", key)],
                json!({"digest":format!("{i:064x}")}),
            )
            .await;
        assert_eq!(response.code, status);
        if status == 429 {
            assert!(
                response.json()["error"]
                    .as_str()
                    .unwrap()
                    .contains("network")
            );
        }
    }
    site.shutdown().await;
}
