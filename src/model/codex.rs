//! pattern: Mixed (needs refactoring).
//! OpenAI Codex backend: a small imperative HTTP/auth shell around pure request and SSE transforms.

use std::{
    collections::BTreeMap,
    env, fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::ModelConfig;

use super::{
    Completion, GenerateRequest, GenerateResponse, ModelClient, ModelError, Role, ToolCall,
    ToolChoice, Usage,
};

const DEFAULT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";
const CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";
const OPENAI_CODEX_PROVIDER: &str = "openai-codex";
const DEFAULT_AUTH_FILE: &str = "~/.pi/agent/auth.json";

/// A model client backed by ChatGPT Plus/Pro Codex subscription auth, following pi's
/// `openai-codex` provider protocol.
pub struct OpenAiCodexClient {
    http: reqwest::Client,
    model: String,
    base_url: String,
    auth_file: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodexCredentials {
    pub access: String,
    pub refresh: String,
    pub expires_ms: u64,
    pub account_id: String,
}

impl OpenAiCodexClient {
    pub fn new(config: &ModelConfig) -> OpenAiCodexClient {
        OpenAiCodexClient {
            http: reqwest::Client::new(),
            model: config.llm.clone(),
            base_url: codex_base_url(config),
            auth_file: expand_auth_path(config.auth_file.as_deref().unwrap_or(DEFAULT_AUTH_FILE)),
        }
    }

    async fn credentials(&self) -> Result<CodexCredentials, ModelError> {
        let text = fs::read_to_string(&self.auth_file).map_err(|source| {
            backend(format!(
                "could not read pi auth file at {}: {source}",
                self.auth_file.display()
            ))
        })?;
        let credentials = parse_pi_codex_auth(&text).map_err(backend)?;
        if credentials.expires_ms > now_ms().saturating_add(60_000) {
            return Ok(credentials);
        }
        let refreshed = self.refresh_credentials(&credentials.refresh).await?;
        let next_text = replace_pi_codex_auth(&text, &refreshed).map_err(backend)?;
        fs::write(&self.auth_file, next_text).map_err(|source| {
            backend(format!(
                "could not update pi auth file at {}: {source}",
                self.auth_file.display()
            ))
        })?;
        Ok(refreshed)
    }

    async fn refresh_credentials(
        &self,
        refresh_token: &str,
    ) -> Result<CodexCredentials, ModelError> {
        #[derive(Deserialize)]
        struct TokenResponse {
            access_token: String,
            refresh_token: String,
            expires_in: u64,
        }

        let response = self
            .http
            .post(CODEX_TOKEN_URL)
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
            .form(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
                ("client_id", CODEX_CLIENT_ID),
            ])
            .send()
            .await
            .map_err(|source| backend(format!("codex token refresh request failed: {source}")))?;
        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(backend(format!(
                "codex token refresh failed ({status}): {}",
                body.trim()
            )));
        }
        let token: TokenResponse = response.json().await.map_err(|source| {
            backend(format!(
                "codex token refresh response was invalid: {source}"
            ))
        })?;
        let account_id = account_id_from_access_token(&token.access_token)?;
        Ok(CodexCredentials {
            access: token.access_token,
            refresh: token.refresh_token,
            expires_ms: now_ms().saturating_add(token.expires_in.saturating_mul(1000)),
            account_id,
        })
    }
}

#[async_trait]
impl ModelClient for OpenAiCodexClient {
    fn model_id(&self) -> &str {
        &self.model
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<GenerateResponse, ModelError> {
        let model = self.model.clone();
        let result: Result<GenerateResponse, ModelError> = async {
            let credentials = self.credentials().await?;
            let body = build_codex_request_body(&self.model, request);
            let response = self
                .http
                .post(codex_responses_url(&self.base_url))
                .headers(codex_headers(&credentials)?)
                .json(&body)
                .send()
                .await
                .map_err(|source| backend(format!("codex request failed: {source}")))?;
            let status = response.status();
            let text = response
                .text()
                .await
                .map_err(|source| backend(format!("codex response body failed: {source}")))?;
            if !status.is_success() {
                return Err(backend(format!(
                    "codex request failed ({status}): {}",
                    friendly_codex_error(&text)
                )));
            }
            parse_codex_sse(&text)
        }
        .await;
        result.map_err(|error| error.with_model(&model))
    }
}

pub fn is_codex_model(config: &ModelConfig) -> bool {
    config.provider == OPENAI_CODEX_PROVIDER
}

pub fn codex_is_configured(config: &ModelConfig) -> bool {
    is_codex_model(config) && !config.llm.trim().is_empty()
}

fn codex_base_url(config: &ModelConfig) -> String {
    if config.endpoint.trim().is_empty() {
        DEFAULT_CODEX_BASE_URL.to_owned()
    } else {
        config.endpoint.trim_end_matches('/').to_owned()
    }
}

fn codex_responses_url(base_url: &str) -> String {
    let normalized = base_url.trim_end_matches('/');
    if normalized.ends_with("/codex/responses") {
        normalized.to_owned()
    } else if normalized.ends_with("/codex") {
        format!("{normalized}/responses")
    } else {
        format!("{normalized}/codex/responses")
    }
}

fn build_codex_request_body(model: &str, request: &GenerateRequest) -> Value {
    let mut body = json!({
        "model": model,
        "store": false,
        "stream": true,
        "instructions": if request.system.is_empty() { "You are a helpful assistant." } else { &request.system },
        "input": codex_input(request),
        "text": { "verbosity": "low" },
        "include": ["reasoning.encrypted_content"],
        "tool_choice": match request.tool_choice {
            ToolChoice::Auto => "auto",
            ToolChoice::Required => "required",
        },
        "parallel_tool_calls": true,
    });
    if !request.tools.is_empty() {
        body["tools"] = Value::Array(
            request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "name": &tool.name,
                        "description": &tool.description,
                        "parameters": &tool.parameters,
                        "strict": false,
                    })
                })
                .collect(),
        );
    }
    if request.thinking != Some(false) {
        body["reasoning"] = json!({ "effort": "low", "summary": "auto" });
    }
    if let Some(format) = &request.response_format {
        body["text"] = json!({
            "format": {
                "type": "json_schema",
                "name": &format.name,
                "schema": &format.schema,
                "strict": true,
            },
            "verbosity": "low",
        });
    }
    body
}

fn codex_input(request: &GenerateRequest) -> Vec<Value> {
    let mut input = Vec::new();
    for message in &request.messages {
        match message.role {
            Role::Assistant if !message.tool_calls.is_empty() => {
                input.extend(message.tool_calls.iter().map(codex_function_call));
                if !message.content.is_empty() {
                    input.push(codex_message("assistant", "output_text", &message.content));
                }
            }
            Role::Tool => input.push(json!({
                "type": "function_call_output",
                "call_id": message.tool_call_id.as_deref().unwrap_or_default(),
                "output": &message.content,
            })),
            Role::Assistant => {
                input.push(codex_message("assistant", "output_text", &message.content))
            }
            Role::User => input.push(codex_message("user", "input_text", &message.content)),
            Role::System => input.push(codex_message("system", "input_text", &message.content)),
        }
    }
    input
}

fn codex_function_call(call: &ToolCall) -> Value {
    json!({
        "type": "function_call",
        "call_id": &call.id,
        "name": &call.name,
        "arguments": &call.arguments,
    })
}

fn codex_message(role: &str, content_type: &str, text: &str) -> Value {
    json!({
        "type": "message",
        "role": role,
        "content": [{ "type": content_type, "text": text }],
    })
}

fn parse_codex_sse(text: &str) -> Result<GenerateResponse, ModelError> {
    let mut reply = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut usage = Usage::default();
    let mut finish_reason = None;

    for event in sse_json_events(text)? {
        let event_type = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match event_type {
            "response.output_text.delta" => {
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    reply.push_str(delta);
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    reasoning.push_str(delta);
                }
            }
            "response.output_item.done" => {
                if let Some(call) = event.get("item").and_then(parse_function_call) {
                    calls.push(call);
                }
            }
            "response.completed" | "response.done" | "response.incomplete" => {
                if let Some(response) = event.get("response") {
                    usage = parse_usage(response.get("usage")).unwrap_or(usage);
                    finish_reason = response
                        .get("status")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| Some(event_type.to_owned()));
                    collect_completed_output(response, &mut reply, &mut calls);
                }
            }
            "response.failed" | "error" => return Err(backend(codex_event_error(&event))),
            _ => {}
        }
    }

    let completion = if !calls.is_empty() {
        Completion::ToolCalls(calls)
    } else if reply.trim().is_empty() {
        Completion::Silent
    } else {
        Completion::Reply(reply)
    };
    Ok(GenerateResponse {
        completion,
        usage,
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        finish_reason,
    })
}

fn collect_completed_output(response: &Value, reply: &mut String, calls: &mut Vec<ToolCall>) {
    let Some(output) = response.get("output").and_then(Value::as_array) else {
        return;
    };
    for item in output {
        if let Some(call) = parse_function_call(item)
            && !calls.iter().any(|existing| existing.id == call.id)
        {
            calls.push(call);
            continue;
        }
        if reply.is_empty()
            && item.get("type").and_then(Value::as_str) == Some("message")
            && let Some(content) = item.get("content").and_then(Value::as_array)
        {
            for block in content {
                if let Some(text) = block
                    .get("text")
                    .or_else(|| block.get("content"))
                    .and_then(Value::as_str)
                {
                    reply.push_str(text);
                }
            }
        }
    }
}

fn parse_function_call(value: &Value) -> Option<ToolCall> {
    (value.get("type").and_then(Value::as_str) == Some("function_call")).then_some(())?;
    Some(ToolCall {
        id: value
            .get("call_id")
            .or_else(|| value.get("id"))
            .and_then(Value::as_str)?
            .to_owned(),
        name: value.get("name").and_then(Value::as_str)?.to_owned(),
        arguments: value
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap_or("{}")
            .to_owned(),
    })
}

fn parse_usage(value: Option<&Value>) -> Option<Usage> {
    let usage = value?;
    Some(Usage {
        prompt_tokens: token_field(usage, &["input_tokens", "prompt_tokens"]),
        completion_tokens: token_field(usage, &["output_tokens", "completion_tokens"]),
        total_tokens: token_field(usage, &["total_tokens"]),
    })
}

fn token_field(value: &Value, names: &[&str]) -> Option<u32> {
    names
        .iter()
        .find_map(|name| value.get(*name).and_then(Value::as_u64))
        .and_then(|n| u32::try_from(n).ok())
}

fn sse_json_events(text: &str) -> Result<Vec<Value>, ModelError> {
    let mut events = Vec::new();
    for chunk in text.split("\n\n") {
        let data = chunk
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("\n");
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        events
            .push(serde_json::from_str(&data).map_err(|source| {
                backend(format!("codex SSE event was invalid JSON: {source}"))
            })?);
    }
    Ok(events)
}

fn parse_pi_codex_auth(text: &str) -> Result<CodexCredentials, String> {
    let file: PiAuthFile = serde_json::from_str(text)
        .map_err(|source| format!("pi auth file is invalid JSON: {source}"))?;
    let credential_value = file.providers.get(OPENAI_CODEX_PROVIDER).ok_or_else(|| {
        "pi auth file has no openai-codex credential; run `pi`, then `/login`".to_owned()
    })?;
    let credential: PiAuthCredential = serde_json::from_value(credential_value.clone())
        .map_err(|source| format!("pi openai-codex credential has an invalid shape: {source}"))?;
    if credential.credential_type != "oauth" {
        return Err(
            "pi openai-codex credential is not an OAuth credential; run `pi`, then `/login`"
                .to_owned(),
        );
    }
    let account_id = credential
        .account_id
        .clone()
        .or_else(|| account_id_from_access_token(&credential.access).ok())
        .ok_or_else(|| {
            "pi openai-codex credential has no accountId and the access token did not contain one"
                .to_owned()
        })?;
    Ok(CodexCredentials {
        access: credential.access.clone(),
        refresh: credential.refresh.clone(),
        expires_ms: credential.expires,
        account_id,
    })
}

fn replace_pi_codex_auth(text: &str, credentials: &CodexCredentials) -> Result<String, String> {
    let mut file: PiAuthFile = serde_json::from_str(text)
        .map_err(|source| format!("pi auth file is invalid JSON: {source}"))?;
    let credential = PiAuthCredential {
        credential_type: "oauth".to_owned(),
        access: credentials.access.clone(),
        refresh: credentials.refresh.clone(),
        expires: credentials.expires_ms,
        account_id: Some(credentials.account_id.clone()),
    };
    file.providers.insert(
        OPENAI_CODEX_PROVIDER.to_owned(),
        serde_json::to_value(credential)
            .map_err(|source| format!("could not serialize codex credential: {source}"))?,
    );
    serde_json::to_string_pretty(&file.providers)
        .map_err(|source| format!("could not serialize pi auth file: {source}"))
}

#[derive(Deserialize, Serialize)]
struct PiAuthFile {
    #[serde(flatten)]
    providers: BTreeMap<String, Value>,
}

#[derive(Deserialize, Serialize)]
struct PiAuthCredential {
    #[serde(rename = "type")]
    credential_type: String,
    access: String,
    refresh: String,
    expires: u64,
    #[serde(rename = "accountId", skip_serializing_if = "Option::is_none")]
    account_id: Option<String>,
}

fn account_id_from_access_token(token: &str) -> Result<String, ModelError> {
    let payload = token
        .split('.')
        .nth(1)
        .ok_or_else(|| backend("codex access token is not a JWT"))?;
    let decoded = URL_SAFE_NO_PAD.decode(payload).map_err(|source| {
        backend(format!(
            "codex access token payload is not base64url: {source}"
        ))
    })?;
    let json: Value = serde_json::from_slice(&decoded)
        .map_err(|source| backend(format!("codex access token payload is not JSON: {source}")))?;
    json.get(JWT_CLAIM_PATH)
        .and_then(|auth| auth.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|account| !account.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| backend("codex access token did not include a ChatGPT account id"))
}

fn codex_headers(credentials: &CodexCredentials) -> Result<HeaderMap, ModelError> {
    let mut headers = HeaderMap::new();
    let auth =
        HeaderValue::from_str(&format!("Bearer {}", credentials.access)).map_err(|source| {
            backend(format!(
                "codex access token was not a valid header: {source}"
            ))
        })?;
    let account = HeaderValue::from_str(&credentials.account_id)
        .map_err(|source| backend(format!("codex account id was not a valid header: {source}")))?;
    headers.insert(AUTHORIZATION, auth);
    headers.insert("chatgpt-account-id", account);
    headers.insert("originator", HeaderValue::from_static("zuihitsu"));
    headers.insert(
        "OpenAI-Beta",
        HeaderValue::from_static("responses=experimental"),
    );
    headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(USER_AGENT, HeaderValue::from_static("zuihitsu"));
    Ok(headers)
}

fn friendly_codex_error(text: &str) -> String {
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(|error| error.get("message").or_else(|| error.get("code")))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| text.trim().to_owned())
}

fn codex_event_error(event: &Value) -> String {
    event
        .get("message")
        .or_else(|| event.get("error").and_then(|error| error.get("message")))
        .and_then(Value::as_str)
        .unwrap_or("codex stream reported an error")
        .to_owned()
}

fn expand_auth_path(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().try_into().unwrap_or(u64::MAX))
        .unwrap_or_default()
}

fn backend(message: impl Into<String>) -> ModelError {
    ModelError::Backend {
        model: String::new(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        Completion, GenerateRequest, Message, Role, ToolCall, ToolChoice, ToolSpec,
    };

    #[test]
    fn pi_auth_file_yields_codex_credentials() {
        let auth = r#"{
            "openai-codex": {
                "type": "oauth",
                "access": "header.payload.sig",
                "refresh": "refresh-token",
                "expires": 4102444800000,
                "accountId": "acct_123"
            }
        }"#;

        let credentials = parse_pi_codex_auth(auth).expect("valid auth file");

        assert_eq!(credentials.access, "header.payload.sig");
        assert_eq!(credentials.refresh, "refresh-token");
        assert_eq!(credentials.expires_ms, 4_102_444_800_000);
        assert_eq!(credentials.account_id, "acct_123");
    }

    #[test]
    fn codex_request_contains_instructions_input_tools_and_reasoning() {
        let request = GenerateRequest {
            system: "You are terse.".to_owned(),
            messages: vec![
                Message::user("Remember Dave likes tea."),
                Message::assistant_tool_calls(vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "run_lua".to_owned(),
                    arguments: r#"{"script":"print('hi')"}"#.to_owned(),
                }]),
                Message::tool_result("call_1", "ok"),
                Message {
                    role: Role::System,
                    content: "Time changed.".to_owned(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            tools: vec![ToolSpec {
                name: "run_lua".to_owned(),
                description: "Execute Lua.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "script": { "type": "string" } },
                    "required": ["script"]
                }),
            }],
            tool_choice: ToolChoice::Auto,
            response_format: None,
            thinking: Some(false),
        };

        let body = build_codex_request_body("gpt-5.4-mini", &request);

        assert_eq!(body["model"], "gpt-5.4-mini");
        assert_eq!(body["instructions"], "You are terse.");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["tool_choice"], "auto");
        assert!(
            body.get("reasoning").is_none(),
            "thinking=false suppresses reasoning"
        );
        assert_eq!(body["tools"][0]["name"], "run_lua");
        assert_eq!(body["input"][1]["type"], "function_call");
        assert_eq!(body["input"][2]["type"], "function_call_output");
        assert_eq!(body["input"][3]["role"], "system");
    }

    #[test]
    fn sse_events_parse_reply_tool_calls_and_usage() {
        let stream = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"run_lua\",\"arguments\":\"{\\\"script\\\":\\\"print(1)\\\"}\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":11,\"total_tokens\":18}}}\n\n"
        );

        let response = parse_codex_sse(stream).expect("valid SSE");

        assert_eq!(
            response.completion,
            Completion::ToolCalls(vec![ToolCall {
                id: "call_1".to_owned(),
                name: "run_lua".to_owned(),
                arguments: r#"{"script":"print(1)"}"#.to_owned(),
            }])
        );
        assert_eq!(response.usage.prompt_tokens, Some(7));
        assert_eq!(response.usage.completion_tokens, Some(11));
        assert_eq!(response.usage.total_tokens, Some(18));
        assert_eq!(response.reasoning, None);
    }
}
