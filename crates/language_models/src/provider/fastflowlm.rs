use std::{collections::HashMap, sync::Arc, time::Duration};

use anyhow::{Context as _, Result, anyhow, ensure};
use fs::Fs;
use futures::{AsyncReadExt, FutureExt, StreamExt, future::BoxFuture, stream};
use gpui::{App, AppContext, AsyncApp, Context, Entity, Subscription, Task, Window};
use http_client::{AsyncBody, HttpClient, Url};
use language_model::chat_completion::ChatCompletionEventMapper;
use language_model::{
    AuthenticateError, ContextSize, LanguageModel, LanguageModelClient,
    LanguageModelCompletionError, LanguageModelCompletionEvent, LanguageModelCompletionStream,
    LanguageModelEffortLevel, LanguageModelId, LanguageModelName, LanguageModelProvider,
    LanguageModelProviderId, LanguageModelProviderName, LanguageModelProviderState,
    LanguageModelRequest, LanguageModelToolChoiceSupport, ModelRateLimiters, ProviderSettingsView,
    SubPageProviderSettings, unavailable_error,
};
use open_ai::{
    ReasoningEffort,
    completion::{ChatCompletionMaxTokensParameter, into_open_ai},
};
use serde::{Deserialize, Serialize};
use settings::{Settings, SettingsStore, update_settings_file};
use ui::prelude::*;
use ui_input::InputField;

use crate::AllLanguageModelSettings;

pub(crate) const PROVIDER_SLUG: &str = "fastflowlm";
const ID: LanguageModelProviderId = LanguageModelProviderId::new(PROVIDER_SLUG);
const NAME: LanguageModelProviderName = LanguageModelProviderName::new("FastFlowLM");
const RUNTIME_CONTEXT_REFRESH_INTERVAL: Duration = Duration::from_secs(15);
const RUNTIME_CONTEXT_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Deserialize)]
struct Catalog {
    data: Vec<Model>,
}

#[derive(Clone, Deserialize)]
struct Model {
    id: String,
    #[serde(default)]
    flm: Capabilities,
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
struct Capabilities {
    tools: bool,
    vlm: bool,
    think: bool,
    reasoning_effort: Vec<String>,
    context_window_override: bool,
    max_position_embeddings: Option<u64>,
}

impl Model {
    fn context_limit(&self) -> Option<u64> {
        self.flm.max_position_embeddings.filter(|limit| *limit > 0)
    }

    fn can_override_context(&self) -> bool {
        self.flm.context_window_override && self.context_limit().is_some()
    }

    fn reasoning_efforts(&self) -> impl Iterator<Item = ReasoningEffort> + '_ {
        self.flm
            .reasoning_effort
            .iter()
            .filter_map(|effort| effort.parse::<ReasoningEffort>().ok())
            .filter(|effort| *effort != ReasoningEffort::None)
    }

    fn language_model(&self) -> LanguageModel {
        LanguageModel {
            supports_tools: self.flm.tools,
            tool_choice_support: LanguageModelToolChoiceSupport {
                auto: self.flm.tools,
                any: self.flm.tools,
                none: self.flm.tools,
            },
            supports_streaming_tools: self.flm.tools,
            supports_images: self.flm.vlm,
            supports_thinking: self.flm.think || self.reasoning_efforts().next().is_some(),
            supports_disabling_thinking: self.flm.think,
            supported_effort_levels: self
                .reasoning_efforts()
                .map(|effort| LanguageModelEffortLevel {
                    name: effort.label().into(),
                    value: effort.value().into(),
                    is_default: false,
                })
                .collect::<Vec<_>>()
                .into(),
            supports_split_token_display: false,
            supports_context_window_override: self.can_override_context(),
            context_window_limit: self.context_limit(),
            ..LanguageModel::new(
                LanguageModelId::from(self.id.clone()),
                LanguageModelName::from(self.id.clone()),
                ID,
                NAME,
                format!("{PROVIDER_SLUG}/{}", self.id),
                self.context_limit().unwrap_or(0),
            )
        }
    }

    fn request(&self, mut request: LanguageModelRequest) -> Result<ChatRequest> {
        let num_ctx = match request.context_size {
            Some(size) if size != ContextSize::Auto && self.can_override_context() => {
                self.context_limit().and_then(|limit| size.num_ctx(limit))
            }
            _ => None,
        };
        let effort = request
            .thinking_allowed
            .then(|| {
                self.reasoning_efforts()
                    .find(|effort| Some(effort.value()) == request.thinking_effort.as_deref())
            })
            .flatten();
        let think = (self.flm.think && effort.is_none()).then_some(request.thinking_allowed);
        request.speed = None;
        let mut chat = into_open_ai(
            request,
            &self.id,
            false,
            false,
            None,
            ChatCompletionMaxTokensParameter::MaxTokens,
            effort,
            self.flm.think || self.reasoning_efforts().next().is_some(),
        )?;
        chat.stream = true;
        chat.stream_options = Some(Default::default());
        Ok(ChatRequest {
            chat,
            think,
            num_ctx,
        })
    }
}

#[derive(Serialize)]
struct ChatRequest {
    #[serde(flatten)]
    chat: open_ai::Request,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_ctx: Option<u64>,
}

#[derive(Deserialize)]
struct StreamMetadata {
    usage: Option<StreamUsage>,
}

#[derive(Deserialize)]
struct StreamUsage {
    max_kv_token_capacity: Option<u64>,
}

fn api_base(value: &str) -> Result<String> {
    let url = Url::parse(value.trim()).context("Enter a valid FastFlowLM server URL")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "Use an HTTP(S) server URL without credentials, a query, or a fragment"
    );
    let url = url.as_str().trim_end_matches('/');
    Ok(if url.ends_with("/v1") {
        url.to_owned()
    } else {
        format!("{url}/v1")
    })
}

async fn discover(client: &dyn HttpClient, api_url: &str) -> Result<Vec<Model>> {
    let mut response = client
        .get(
            &format!("{api_url}/models?installed=true&include=capabilities"),
            AsyncBody::default(),
            false,
        )
        .await
        .context("Could not reach the FastFlowLM server")?;
    ensure!(
        response.status().is_success(),
        "FastFlowLM model discovery returned HTTP {}",
        response.status()
    );
    let mut body = String::new();
    response.body_mut().read_to_string(&mut body).await?;
    let mut models = serde_json::from_str::<Catalog>(&body)
        .context("Invalid FastFlowLM model catalog")?
        .data;
    models.retain(|model| !model.id.trim().is_empty());
    models.sort_by(|left, right| left.id.cmp(&right.id));
    models.dedup_by(|left, right| left.id == right.id);
    Ok(models)
}

#[derive(Deserialize)]
struct RunningModels {
    models: Vec<RunningModel>,
}

#[derive(Deserialize)]
struct RunningModel {
    name: Option<String>,
    model: Option<String>,
    context_length: Option<serde_json::Value>,
}

async fn running_context_windows(
    client: &dyn HttpClient,
    api_url: &str,
) -> Result<HashMap<String, u64>> {
    let server_url = api_url
        .strip_suffix("/v1")
        .context("Invalid FastFlowLM API base")?;
    let mut response = client
        .get(&format!("{server_url}/api/ps"), AsyncBody::default(), false)
        .await?;
    ensure!(
        response.status().is_success(),
        "FastFlowLM running-model query returned HTTP {}",
        response.status()
    );
    let mut body = String::new();
    response.body_mut().read_to_string(&mut body).await?;
    let mut windows = HashMap::<String, u64>::new();
    for model in serde_json::from_str::<RunningModels>(&body)?.models {
        let Some(capacity) = model
            .context_length
            .and_then(|value| value.as_u64())
            .filter(|capacity| *capacity > 0)
        else {
            continue;
        };
        for id in [model.name, model.model].into_iter().flatten() {
            windows
                .entry(id)
                .and_modify(|current| *current = (*current).min(capacity))
                .or_insert(capacity);
        }
    }
    Ok(windows)
}

pub struct State {
    client: Arc<dyn HttpClient>,
    server_url: Option<String>,
    models: Vec<Model>,
    connected: bool,
    error: Option<String>,
    refreshing: bool,
    refresh_generation: u64,
    refresh_task: Option<Task<()>>,
    runtime_context_windows: HashMap<String, u64>,
    runtime_context_task: Option<Task<()>>,
    runtime_context_timer: Option<Task<()>>,
    _subscription: Subscription,
}

impl State {
    fn refresh_runtime_context(&mut self, cx: &mut Context<Self>) {
        if self.runtime_context_task.is_some() {
            return;
        }
        let Some(server_url) = self.server_url.clone() else {
            return;
        };
        self.runtime_context_timer = None;
        let client = self.client.clone();
        self.runtime_context_task = Some(cx.spawn(async move |this, cx| {
            let request = async {
                let api_url = api_base(&server_url)?;
                running_context_windows(client.as_ref(), &api_url).await
            }
            .fuse();
            let timeout = cx
                .background_executor()
                .timer(RUNTIME_CONTEXT_TIMEOUT)
                .fuse();
            futures::pin_mut!(request, timeout);
            let result = futures::select! {
                result = request => result,
                () = timeout => Err(anyhow!("FastFlowLM running-model query timed out")),
            };
            this.update(cx, |state, cx| {
                state.runtime_context_task = None;
                let windows = match result {
                    Ok(windows) => windows,
                    Err(error) => {
                        log::debug!("FastFlowLM context capacity: {error:#}");
                        HashMap::new()
                    }
                };
                if state.runtime_context_windows != windows {
                    state.runtime_context_windows = windows;
                    cx.notify();
                }
                state.runtime_context_timer = Some(cx.spawn(async move |this, cx| {
                    cx.background_executor()
                        .timer(RUNTIME_CONTEXT_REFRESH_INTERVAL)
                        .await;
                    this.update(cx, State::refresh_runtime_context).ok();
                }));
            })
            .ok();
        }));
    }

    fn refresh(&mut self, cx: &mut Context<Self>) -> Task<Result<()>> {
        let Some(server_url) = self.server_url.clone() else {
            return Task::ready(Err(anyhow!("Set the FastFlowLM server URL first")));
        };
        self.refresh_generation += 1;
        let generation = self.refresh_generation;
        self.refreshing = true;
        self.error = None;
        cx.notify();
        let client = self.client.clone();
        cx.spawn(async move |this, cx| {
            let result = match api_base(&server_url) {
                Ok(api_url) => discover(client.as_ref(), &api_url).await,
                Err(error) => Err(error),
            };
            this.update(cx, |this, cx| {
                if this.refresh_generation != generation {
                    return Err(anyhow!("FastFlowLM model discovery was superseded"));
                }
                this.refreshing = false;
                let result = match result {
                    Ok(models) => {
                        this.models = models;
                        this.connected = true;
                        Ok(())
                    }
                    Err(error) => {
                        this.error = Some(format!("{error:#}"));
                        Err(error)
                    }
                };
                cx.notify();
                result
            })?
        })
    }

    fn start_refresh(&mut self, cx: &mut Context<Self>) {
        let task = self.refresh(cx);
        self.refresh_task = Some(cx.spawn(async move |_, _| {
            if let Err(error) = task.await {
                log::debug!("FastFlowLM model discovery: {error:#}");
            }
        }));
    }
}

pub struct FastFlowLmLanguageModelProvider {
    state: Entity<State>,
    request_limiters: ModelRateLimiters,
}

impl FastFlowLmLanguageModelProvider {
    pub fn new(client: Arc<dyn HttpClient>, cx: &mut App) -> Self {
        let state = cx.new(|cx| State {
            client,
            server_url: server_url(cx),
            models: Vec::new(),
            connected: false,
            error: None,
            refreshing: false,
            refresh_generation: 0,
            refresh_task: None,
            runtime_context_windows: HashMap::new(),
            runtime_context_task: None,
            runtime_context_timer: None,
            _subscription: cx.observe_global::<SettingsStore>(|this: &mut State, cx| {
                let url = server_url(cx);
                if this.server_url != url {
                    this.server_url = url;
                    this.models.clear();
                    this.connected = false;
                    this.error = None;
                    this.refreshing = false;
                    this.refresh_generation += 1;
                    this.refresh_task = None;
                    this.runtime_context_windows.clear();
                    this.runtime_context_task = None;
                    this.runtime_context_timer = None;
                    if this.server_url.is_some() {
                        this.start_refresh(cx);
                        this.refresh_runtime_context(cx);
                    }
                    cx.notify();
                }
            }),
        });
        state.update(cx, |state, cx| {
            if state.server_url.is_some() {
                state.start_refresh(cx);
            }
        });
        Self {
            state,
            request_limiters: ModelRateLimiters::default(),
        }
    }
}

fn server_url(cx: &App) -> Option<String> {
    AllLanguageModelSettings::get_global(cx)
        .fastflowlm_api_url
        .as_ref()
        .map(|url| url.trim().to_owned())
        .filter(|url| !url.is_empty())
}

impl LanguageModelProviderState for FastFlowLmLanguageModelProvider {
    type ObservableEntity = State;

    fn observable_entity(&self) -> Option<Entity<Self::ObservableEntity>> {
        Some(self.state.clone())
    }
}

impl LanguageModelProvider for FastFlowLmLanguageModelProvider {
    fn id(&self) -> LanguageModelProviderId {
        ID
    }
    fn name(&self) -> LanguageModelProviderName {
        NAME
    }

    fn default_model(&self, cx: &App) -> Option<LanguageModel> {
        self.state
            .read(cx)
            .models
            .first()
            .map(Model::language_model)
    }

    fn default_fast_model(&self, _: &App) -> Option<LanguageModel> {
        None
    }

    fn provided_models(&self, cx: &App) -> Vec<LanguageModel> {
        self.state
            .read(cx)
            .models
            .iter()
            .map(Model::language_model)
            .collect()
    }

    fn usage_display_context_window(&self, model: &LanguageModel, cx: &App) -> Option<Option<u64>> {
        let state = self.state.read(cx);
        Some(
            state
                .runtime_context_windows
                .get(model.id.0.as_ref())
                .copied()
                .or_else(|| {
                    state
                        .models
                        .iter()
                        .find(|candidate| candidate.id == model.id.0.as_ref())?
                        .context_limit()
                }),
        )
    }

    fn refresh_usage_display_context_window(&self, cx: &mut App) {
        self.state.update(cx, State::refresh_runtime_context);
    }

    fn is_authenticated(&self, cx: &App) -> bool {
        self.state.read(cx).connected
    }

    fn authenticate(&self, cx: &mut App) -> Task<Result<(), AuthenticateError>> {
        self.state.update(cx, |state, cx| {
            if state.connected {
                return Task::ready(Ok(()));
            }
            if state.server_url.is_none() {
                return Task::ready(Err(AuthenticateError::CredentialsNotFound));
            }
            let task = state.refresh(cx);
            cx.spawn(async move |_, _| task.await.map_err(AuthenticateError::from))
        })
    }

    fn missing_credentials_error_message(&self) -> SharedString {
        "Configure the FastFlowLM server URL in Settings > AI > LLM Providers.".into()
    }

    fn authentication_error_message(&self) -> SharedString {
        "FastFlowLM rejected the request. Check the server URL and access settings.".into()
    }

    fn settings_view(&self, _: &mut App) -> Option<ProviderSettingsView> {
        let state = self.state.clone();
        Some(ProviderSettingsView::SubPage(SubPageProviderSettings::new(
            move |window, cx| {
                cx.new(|cx| {
                    cx.observe(&state, |_: &mut ConfigurationView, _, cx| cx.notify())
                        .detach();
                    let url = state.read(cx).server_url.clone().unwrap_or_default();
                    let input = cx.new(|cx| {
                        let input = InputField::new(window, cx, "http://localhost:52625")
                            .label("Server URL");
                        input.set_text(&url, window, cx);
                        input
                    });
                    ConfigurationView {
                        state: state.clone(),
                        input,
                        error: None,
                    }
                })
                .into()
            },
        )))
    }
}

impl LanguageModelClient for FastFlowLmLanguageModelProvider {
    fn stream_completion(
        &self,
        model: &LanguageModel,
        request: LanguageModelRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<'static, Result<LanguageModelCompletionStream, LanguageModelCompletionError>>
    {
        let config = self.state.read_with(cx, |state, _| {
            let model = state
                .models
                .iter()
                .find(|candidate| candidate.id == model.id.0.as_ref())
                .ok_or_else(|| unavailable_error(model))?;
            let url = state
                .server_url
                .as_deref()
                .ok_or_else(|| anyhow!("FastFlowLM server URL is not set"))?;
            Ok::<_, LanguageModelCompletionError>((
                state.client.clone(),
                api_base(url)?,
                model.request(request)?,
            ))
        });
        let limiter = self.request_limiters.for_model(&model.id);
        let future = limiter.stream(async move {
            let (client, api_url, request) = config?;
            let events = open_ai::stream_keyless_completion::<_, StreamMetadata>(
                client.as_ref(),
                NAME.0.as_str(),
                &api_url,
                &request,
            )
            .await?;
            let mut mapper = ChatCompletionEventMapper::new();
            Ok::<_, LanguageModelCompletionError>(events.flat_map(move |event| {
                stream::iter(match event {
                    Ok((event, metadata)) => map_event(&mut mapper, event, metadata),
                    Err(error) => vec![Err(error.into())],
                })
            }))
        });
        let executor = cx.background_executor().clone();
        async move {
            Ok(language_model::stream_in_background(
                future.await?.boxed(),
                executor,
            ))
        }
        .boxed()
    }
}

fn map_event(
    mapper: &mut ChatCompletionEventMapper,
    event: open_ai::ResponseStreamEvent,
    metadata: StreamMetadata,
) -> Vec<Result<LanguageModelCompletionEvent, LanguageModelCompletionError>> {
    let mut events = mapper.map_event(event);
    if matches!(
        events.first(),
        Some(Ok(LanguageModelCompletionEvent::UsageUpdate(_)))
    ) {
        let capacity = metadata
            .usage
            .and_then(|usage| usage.max_kv_token_capacity)
            .filter(|capacity| *capacity > 0);
        events.insert(0, Ok(LanguageModelCompletionEvent::ContextWindow(capacity)));
    }
    events
}

struct ConfigurationView {
    state: Entity<State>,
    input: Entity<InputField>,
    error: Option<String>,
}

impl Render for ConfigurationView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let state = self.state.read(cx);
        let status = if state.refreshing {
            "Discovering installed models...".to_owned()
        } else if let Some(error) = &state.error {
            error.clone()
        } else if state.connected {
            format!("Installed models: {}", state.models.len())
        } else {
            "Enter the address of a running FastFlowLM server. No API key is required.".to_owned()
        };
        v_flex()
            .gap_2()
            .child(self.input.clone())
            .child(
                Button::new("connect-fastflowlm", "Save and Refresh").on_click(cx.listener(
                    |this, _, _, cx| {
                        let url = this.input.read(cx).text(cx).trim().to_owned();
                        this.error = if url.is_empty() {
                            None
                        } else {
                            api_base(&url).err().map(|error| error.to_string())
                        };
                        if this.error.is_none() {
                            if this.state.read(cx).server_url.as_deref() == Some(url.as_str()) {
                                this.state.update(cx, |state, cx| state.start_refresh(cx));
                            } else {
                                let fs = <dyn Fs>::global(cx);
                                update_settings_file(fs, cx, move |settings, _| {
                                    settings
                                        .language_models
                                        .get_or_insert_default()
                                        .fastflowlm
                                        .get_or_insert_default()
                                        .api_url = Some(url);
                                });
                            }
                        }
                        cx.notify();
                    },
                )),
            )
            .child(Label::new(self.error.clone().unwrap_or(status)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::TryStreamExt;
    use serde_json::json;

    #[gpui::test]
    async fn fastflowlm_usage_display_refreshes_and_falls_back(cx: &mut gpui::TestAppContext) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        cx.update(|cx| {
            let settings_store = SettingsStore::test(cx);
            cx.set_global(settings_store);
        });
        let queries = Arc::new(AtomicUsize::new(0));
        let client = http_client::FakeHttpClient::create(move |request| {
            let queries = queries.clone();
            async move {
                assert_eq!(request.uri().path(), "/api/ps");
                assert!(!request.headers().contains_key("authorization"));
                let (status, body) = match queries.fetch_add(1, Ordering::SeqCst) {
                    0 => (
                        200,
                        json!({"models":[
                            {"name":"capable","context_length":65536},
                            {"model":"capable","context_length":32768},
                            {"name":"plain","context_length":"invalid"},
                            {"name":"unrelated","context_length":4096}
                        ]}),
                    ),
                    1 => (200, json!({"models":[]})),
                    2 => (
                        200,
                        json!({"models":[{"name":"capable","context_length":16384}]}),
                    ),
                    _ => (503, json!({})),
                };
                Ok(http_client::Response::builder()
                    .status(status)
                    .body(AsyncBody::from(body.to_string()))?)
            }
        });
        let provider = cx.update(|cx| FastFlowLmLanguageModelProvider::new(client, cx));
        provider.state.update(cx, |state, _| {
            state.server_url = Some("http://fastflowlm.test/v1/".to_owned());
            state.models = serde_json::from_value(json!([
                {"id":"capable","flm":{"max_position_embeddings":131072}},
                {"id":"plain"}
            ]))
            .expect("test catalog");
        });
        let models = cx.update(|cx| provider.provided_models(cx));
        for expected in [Some(32768), Some(131072), Some(16384), Some(131072)] {
            cx.update(|cx| provider.refresh_usage_display_context_window(cx));
            cx.run_until_parked();
            cx.update(|cx| {
                assert_eq!(
                    provider.usage_display_context_window(&models[0], cx),
                    Some(expected)
                );
                assert_eq!(
                    provider.usage_display_context_window(&models[1], cx),
                    Some(None)
                );
            });
        }
    }

    #[gpui::test]
    async fn fastflowlm_discovers_and_streams_without_an_api_key(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            let settings_store = SettingsStore::test(cx);
            cx.set_global(settings_store);
        });
        let client = http_client::FakeHttpClient::create(|mut request| async move {
            assert!(!request.headers().contains_key("authorization"));
            let body = match request.uri().path() {
                "/v1/models" => {
                    assert_eq!(
                        request.uri().query(),
                        Some("installed=true&include=capabilities")
                    );
                    json!({"data": [
                        {"id":"capable","flm":{
                            "tools":true,"vlm":true,"think":true,
                            "reasoning_effort":["low","high"],"context_window_override":true,
                            "default_context_length":4096,"max_position_embeddings":32768
                        }},
                        {"id":"plain"}
                    ]})
                    .to_string()
                }
                "/v1/chat/completions" => {
                    let mut body = String::new();
                    request.body_mut().read_to_string(&mut body).await?;
                    let request: serde_json::Value = serde_json::from_str(&body)?;
                    assert_eq!(request["num_ctx"], 8192);
                    assert_eq!(request["max_tokens"], 96);
                    assert_eq!(request["think"], false);
                    assert_eq!(request["stream_options"]["include_usage"], true);
                    concat!(
                                            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
                                            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"max_kv_token_capacity\":8192}}\n\n",
                                            "data: [DONE]\n\n"
                                        ).to_owned()
                }
                path => panic!("Unexpected FastFlowLM endpoint {path}"),
            };
            Ok(http_client::Response::builder()
                .status(200)
                .body(AsyncBody::from(body))?)
        });
        let provider = cx.update(|cx| FastFlowLmLanguageModelProvider::new(client, cx));
        provider.state.update(cx, |state, _| {
            state.server_url = Some("http://fastflowlm.test/".to_owned());
        });
        cx.update(|cx| provider.authenticate(cx))
            .await
            .expect("model discovery");
        let models = cx.update(|cx| provider.provided_models(cx));
        assert_eq!(models.len(), 2);
        let model = &models[0];
        assert!(
            model.supports_tools && model.supports_images && model.supports_context_window_override
        );
        assert_eq!(model.context_window_limit, Some(32768));
        assert!(
            models
                .iter()
                .all(|model| !model.supports_split_token_display())
        );
        assert!(!models[1].supports_context_window_override);
        let events: Vec<_> = provider
            .stream_completion(
                model,
                LanguageModelRequest {
                    context_size: Some(ContextSize::Quarter),
                    max_output_tokens: Some(96),
                    ..Default::default()
                },
                &cx.to_async(),
            )
            .await
            .expect("chat stream")
            .try_collect()
            .await
            .expect("completion events");
        assert!(matches!(events.as_slice(), [
                                LanguageModelCompletionEvent::Text(text),
                                LanguageModelCompletionEvent::ContextWindow(Some(8192)),
                                LanguageModelCompletionEvent::UsageUpdate(usage),
                            ] if text == "hello" && usage.input_tokens == 12 && usage.output_tokens == 3));
    }

    #[test]
    fn fastflowlm_request_does_not_override_an_unsupported_model() {
        let model: Model = serde_json::from_value(json!({
            "id": "flash",
            "flm": {"max_position_embeddings": 32768, "default_context_length": 1024}
        }))
        .expect("model");
        let request = model
            .request(LanguageModelRequest {
                context_size: Some(ContextSize::Full),
                ..Default::default()
            })
            .expect("request");
        assert!(request.num_ctx.is_none());
        assert!(request.think.is_none());
    }

    #[test]
    fn fastflowlm_usage_without_capacity_reports_unknown() {
        let event = serde_json::from_value(json!({"choices": [], "usage": {
            "prompt_tokens": 12, "completion_tokens": 3
        }}))
        .expect("event");
        let metadata = serde_json::from_value(json!({"usage": {}})).expect("metadata");
        let events = map_event(&mut ChatCompletionEventMapper::new(), event, metadata);
        assert!(matches!(
            events.as_slice(),
            [
                Ok(LanguageModelCompletionEvent::ContextWindow(None)),
                Ok(LanguageModelCompletionEvent::UsageUpdate(_)),
            ]
        ));
    }
}
