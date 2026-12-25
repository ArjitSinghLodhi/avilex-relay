use std::io::Read;
use std::time::Duration;

const MAX_PAGE_BYTES: u64 = 128 * 1024;
const MAX_SEARCH_RESULTS: usize = 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResearchDirective {
    Search(String),
    Fetch(String),
    Summary(String),
}

struct SearchResultEntry {
    title: String,
    url: String,
    snippet: String,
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

pub(crate) fn create_web_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .max_idle_connections_per_host(2)
        .build()
        .new_agent()
}

pub(crate) fn execute_search(
    web_agent: &ureq::Agent,
    query: &str,
    max_search_snippets_chars: usize,
) -> String {
    let mut html = None;
    let mut last_err = String::from("Unknown search error");

    for attempt in 0..2 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_secs(2));
        }
        match fetch_ddg_search_html(web_agent, query) {
            Ok(body) => {
                html = Some(body);
                break;
            }
            Err(err) => {
                last_err = err;
            }
        }
    }

    let Some(html) = html else {
        return format!("Search failed for '{query}': {last_err}");
    };

    let entries = extract_search_results(&html, MAX_SEARCH_RESULTS);

    if entries.is_empty() {
        let preview = html2text::from_read(html.as_bytes(), 100)
            .map(|t| truncate_chars(&t, 300))
            .unwrap_or_else(|_| String::from("(unparseable HTML)"));
        return format!("No web results extracted for '{query}'. Search page response:\n{preview}");
    }

    let mut formatted_results = String::new();
    for (idx, entry) in entries.iter().enumerate() {
        formatted_results.push_str(&format!(
            "{}. {}\n   URL: {}\n   Snippet: {}\n\n",
            idx + 1,
            entry.title,
            entry.url,
            entry.snippet
        ));
    }

    let bounded_results = truncate_chars(&formatted_results, max_search_snippets_chars);
    format!(
        "Search results for '{query}' ({} results):\n\n{bounded_results}\nUse <fetch>https://...</fetch> to read any full page above, or output <summary>...</summary> if the snippets already answer the question.",
        entries.len()
    )
}

pub(crate) struct FetchOutcome {
    pub(crate) observation_text: String,
    pub(crate) is_verified_source: bool,
}

pub(crate) fn fetch_and_clean_url(
    web_agent: &ureq::Agent,
    url: &str,
    max_excerpt_chars: usize,
    max_search_snippets_chars: usize,
) -> FetchOutcome {
    let trimmed_url = url.trim();
    if !trimmed_url.starts_with("http://") && !trimmed_url.starts_with("https://") {
        return FetchOutcome {
            observation_text: format!(
                "Invalid URL '{trimmed_url}': only http:// and https:// are supported."
            ),
            is_verified_source: false,
        };
    }

    if let Some(search_query) = extract_search_engine_query(trimmed_url) {
        return FetchOutcome {
            observation_text: execute_search(web_agent, &search_query, max_search_snippets_chars),
            is_verified_source: false,
        };
    }

    let raw_html = match fetch_raw_html(web_agent, trimmed_url) {
        Ok(body) => body,
        Err(fetch_err) => {
            return FetchOutcome {
                observation_text: format!("Failed to fetch '{trimmed_url}': {fetch_err}"),
                is_verified_source: false,
            };
        }
    };

    match html2text::from_read(raw_html.as_bytes(), 100) {
        Ok(cleaned_text) => FetchOutcome {
            observation_text: truncate_chars(&cleaned_text, max_excerpt_chars),
            is_verified_source: true,
        },
        Err(parse_err) => FetchOutcome {
            observation_text: format!("Failed to parse HTML from '{trimmed_url}': {parse_err}"),
            is_verified_source: false,
        },
    }
}

fn unwrap_ddg_url(raw_href: &str) -> String {
    let trimmed = raw_href.trim();
    if trimmed.contains("/y.js") {
        return String::new();
    }

    if trimmed.contains("/l/")
        && let Some((_, query_part)) = trimmed.split_once('?')
    {
        for pair in query_part.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && k == "uddg"
            {
                let decoded = percent_decode(v);
                if !decoded.trim().is_empty() {
                    return decoded;
                }
            }
        }
    }

    if let Some(stripped) = trimmed.strip_prefix("//") {
        format!("https://{stripped}")
    } else {
        trimmed.to_owned()
    }
}

fn is_valid_result_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return false;
    }

    let without_scheme = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .unwrap_or("");
    let host = without_scheme
        .split(['/', '?', '#', ':'])
        .next()
        .unwrap_or("");

    let is_local = host.is_empty()
        || host == "localhost"
        || host.ends_with(".local")
        || host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("169.254.")
        || host == "0.0.0.0"
        || host.starts_with("[::1]");

    let is_ddg = host == "duckduckgo.com" || host.ends_with(".duckduckgo.com");

    !is_local && !is_ddg
}

fn extract_search_results(html: &str, limit: usize) -> Vec<SearchResultEntry> {
    let mut results = Vec::new();
    let mut cursor = html;

    while let Some(a_pos) = cursor.find("<a ") {
        cursor = &cursor[a_pos + 3..];
        let tag_end = cursor.find('>').unwrap_or(cursor.len());
        let tag_attrs = &cursor[..tag_end];
        cursor = &cursor[tag_end..];

        let is_result_anchor = extract_attr(tag_attrs, "class")
            .is_some_and(|c| c.split_whitespace().any(|cls| cls == "result__a"));
        if !is_result_anchor {
            continue;
        }

        let Some(raw_href) = extract_attr(tag_attrs, "href") else {
            continue;
        };
        let resolved = unwrap_ddg_url(&raw_href);
        if !is_valid_result_url(&resolved)
            || results
                .iter()
                .any(|r: &SearchResultEntry| r.url == resolved)
        {
            continue;
        }

        let title = if let Some(after_open) = cursor.strip_prefix('>')
            && let Some(close_pos) = after_open.find("</a>")
        {
            html_fragment_to_plain(&after_open[..close_pos])
        } else {
            resolved.clone()
        };

        let block_tail = &cursor[..cursor.len().min(3000)];
        let snippet = extract_class_inner_text(block_tail, "result__snippet")
            .unwrap_or_else(|| String::from("(No snippet available)"));

        results.push(SearchResultEntry {
            title: if title.is_empty() {
                resolved.clone()
            } else {
                title
            },
            url: resolved,
            snippet,
        });

        if results.len() >= limit {
            break;
        }
    }

    results
}

fn extract_class_inner_text(html: &str, target_class: &str) -> Option<String> {
    let mut cursor = html;
    while let Some(lt_pos) = cursor.find('<') {
        cursor = &cursor[lt_pos + 1..];
        let tag_end = cursor.find('>')?;
        let tag_header = &cursor[..tag_end];
        cursor = &cursor[tag_end + 1..];

        if tag_header.starts_with('/') {
            continue;
        }
        let tag_name = tag_header.split_whitespace().next().unwrap_or("");
        if tag_name.is_empty() {
            continue;
        }

        let classes = extract_attr(tag_header, "class").unwrap_or_default();
        if classes.split_whitespace().any(|cls| cls == "result__a") {
            return None;
        }
        if classes.split_whitespace().any(|cls| cls == target_class) {
            let close_tag = format!("</{tag_name}>");
            let end_pos = cursor.find(&close_tag).unwrap_or(cursor.len());
            let cleaned = html_fragment_to_plain(&cursor[..end_pos]);
            if !cleaned.is_empty() {
                return Some(cleaned);
            }
        }
    }
    None
}

fn html_fragment_to_plain(fragment: &str) -> String {
    html2text::from_read(fragment.as_bytes(), 1000)
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

fn fetch_ddg_search_html(web_agent: &ureq::Agent, query: &str) -> Result<String, String> {
    let endpoint = concat!("https://html.", "duckduckgo.com", "/html/");
    let referer = concat!("https://html.", "duckduckgo.com", "/");
    let form_body = format!("q={}&b=&kl=", percent_encode(query));

    let response = web_agent
        .post(endpoint)
        .header("User-Agent", USER_AGENT)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Origin", "https://duckduckgo.com")
        .header("Referer", referer)
        .send(form_body.as_bytes())
        .map_err(|err| format!("DuckDuckGo POST error: {err}"))?;

    let status = response.status();
    if status.as_u16() == 202 {
        return Err(String::from(
            "DuckDuckGo returned HTTP 202 (bot/anomaly check triggered)",
        ));
    }

    let mut body = String::new();
    response
        .into_body()
        .into_reader()
        .take(MAX_PAGE_BYTES)
        .read_to_string(&mut body)
        .map_err(|e| format!("Failed reading DuckDuckGo response body: {e}"))?;
    Ok(body)
}

fn fetch_raw_html(web_agent: &ureq::Agent, url: &str) -> Result<String, String> {
    let response = web_agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .call()
        .map_err(|err| format!("HTTP GET error: {err}"))?;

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
        return Err(format!("Unsupported content-type '{content_type}'"));
    }

    let mut body = String::new();
    response
        .into_body()
        .into_reader()
        .take(MAX_PAGE_BYTES)
        .read_to_string(&mut body)
        .map_err(|e| format!("Failed reading response body: {e}"))?;
    Ok(body)
}

fn extract_search_engine_query(url: &str) -> Option<String> {
    let is_search_engine = url.contains("https://google.com")
        || url.contains("https://bing.com")
        || url.contains("https://brave.com")
        || url.contains("duckduckgo.com");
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
