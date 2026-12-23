use std::io::Read;
use std::time::Duration;

const MAX_PAGE_BYTES: u64 = 128 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResearchDirective {
    Search(String),
    Fetch(String),
    Summary(String),
}

pub(crate) fn parse_directive(text: &str) -> Option<ResearchDirective> {
    if let Some(summary) = extract_tag(text, "summary") {
        return Some(ResearchDirective::Summary(summary));
    }
    if let Some(query) = extract_tag(text, "search") {
        return Some(ResearchDirective::Search(query));
    }
    if let Some(url) = extract_tag(text, "fetch") {
        return Some(ResearchDirective::Fetch(url));
    }
    None
}

fn extract_tag(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)? + open.len();
    let end = text[start..].find(&close)? + start;
    let inner = text[start..end].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_owned())
    }
}

const USER_AGENT: &str = "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0";

pub(crate) fn execute_search(
    query: &str,
    max_excerpt_chars: usize,
    max_search_snippets_chars: usize,
) -> (String, Vec<String>) {
    let encoded = percent_encode(query);
    let base = concat!("https://search.", "brave.com", "/search?q=");
    let search_url = format!("{base}{encoded}&source=web");

    let mut html = None;
    for attempt in 0..2 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_secs(3));
        }
        if let Ok(body) = fetch_raw_html(&search_url) {
            html = Some(body);
            break;
        }
    }

    let Some(html) = html else {
        return (
            format!(
                "Search temporarily rate-limited for '{query}'. Answer directly or retry shortly."
            ),
            Vec::new(),
        );
    };

    let urls = extract_result_urls(&html, 3);
    eprintln!("[research] Extracted URLs for '{query}': {urls:?}");
    if urls.is_empty() {
        return (
            format!("No web results found for '{query}'. Try a different query."),
            Vec::new(),
        );
    }

    let snippets = html2text::from_read(html.as_bytes(), 100)
        .map(|t| truncate_chars(&t, max_search_snippets_chars))
        .unwrap_or_default();

    let mut report =
        format!("Search results for '{query}':\n\n--- Search Snippets ---\n{snippets}\n");
    for (idx, url) in urls.iter().enumerate() {
        let excerpt = fetch_and_clean_url(url, max_excerpt_chars, max_search_snippets_chars);
        report.push_str(&format!(
            "\n--- Source {} | SOURCE URL: {url} ---\n{excerpt}\n",
            idx + 1
        ));
    }

    (report, urls)
}

pub(crate) fn fetch_and_clean_url(
    url: &str,
    max_excerpt_chars: usize,
    max_search_snippets_chars: usize,
) -> String {
    let trimmed = url.trim();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return format!("Invalid URL '{trimmed}': only http:// and https:// are supported.");
    }

    if let Some(query) = extract_search_engine_query(trimmed) {
        return execute_search(&query, max_excerpt_chars, max_search_snippets_chars).0;
    }

    let Ok(html) = fetch_raw_html(trimmed) else {
        return format!("Failed to fetch '{trimmed}'.");
    };

    let Ok(text) = html2text::from_read(html.as_bytes(), 100) else {
        return format!("Failed to parse HTML from '{trimmed}'.");
    };
    truncate_chars(&text, max_excerpt_chars)
}

fn is_valid_result_url(url: &str) -> bool {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return false;
    }
    let blocked_substrings = [
        "brave.com",
        "brave.app",
        "brave.software",
        "hackerone.com/brave",
        "google.com",
        "duckduckgo.com",
        "gstatic.com",
        "w3.org",
        "schema.org",
    ];
    !blocked_substrings
        .iter()
        .any(|blocked| url.contains(blocked))
}

fn extract_result_urls(html: &str, limit: usize) -> Vec<String> {
    let mut urls = Vec::new();
    let mut cursor = html;

    while let Some(a_pos) = cursor.find("<a ") {
        cursor = &cursor[a_pos + 3..];
        let tag_end = cursor.find('>').unwrap_or(cursor.len());
        let tag_attrs = &cursor[..tag_end];
        cursor = &cursor[tag_end..];

        if let Some(raw_href) = extract_attr(tag_attrs, "href")
            && is_valid_result_url(&raw_href)
            && !urls.contains(&raw_href)
        {
            urls.push(raw_href);
            if urls.len() >= limit {
                break;
            }
        }
    }

    urls
}

fn fetch_raw_html(url: &str) -> Result<String, ()> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .new_agent();

    let response = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .call()
        .map_err(|e| {
            eprintln!("[research] HTTP GET error for '{url}': {e}");
        })?;

    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !content_type.is_empty()
        && !content_type.contains("text/")
        && !content_type.contains("html")
        && !content_type.contains("xml")
        && !content_type.contains("json")
    {
        return Err(());
    }

    let mut body = String::new();
    response
        .into_body()
        .into_reader()
        .take(MAX_PAGE_BYTES)
        .read_to_string(&mut body)
        .map_err(|_| ())?;
    Ok(body)
}

fn extract_search_engine_query(url: &str) -> Option<String> {
    let is_search_engine = url.contains("google.com/search")
        || url.contains("https://bing.com")
        || url.contains("https://brave.com")
        || url.contains("https://duckduckgo.com");
    if !is_search_engine {
        return None;
    }
    let query_part = url.split_once('?')?.1;
    for pair in query_part.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "q"
        {
            let decoded = percent_decode(v);
            if !decoded.trim().is_empty() {
                return Some(decoded);
            }
        }
    }
    None
}

fn extract_attr(attrs: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=");
    let pos = attrs.find(&needle)?;
    let rest = attrs[pos + needle.len()..].trim_start();
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(inner[..end].to_owned())
    } else {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        Some(rest[..end].to_owned())
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let compact: String = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let mut chars = compact.chars();
    let slice: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{slice}\n...[truncated]")
    } else {
        slice
    }
}

pub(crate) fn strip_tags(text: &str, tags: &[&str]) -> String {
    let mut cleaned = text.to_owned();
    for tag in tags {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        while let Some(start) = cleaned.find(&open) {
            if let Some(rel_end) = cleaned[start..].find(&close) {
                let end = start + rel_end + close.len();
                cleaned.replace_range(start..end, "");
            } else {
                cleaned.truncate(start);
                break;
            }
        }
    }
    cleaned.trim_start().to_owned()
}
