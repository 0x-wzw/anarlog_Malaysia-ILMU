mod live;

use std::path::Path;

use owhisper_interface::ListenParams;

use crate::adapter::openai_compatible_batch::{OpenAICompatibleBatchConfig, transcribe};
use crate::adapter::{
    BatchFuture, BatchSttAdapter, ClientWithMiddleware, LanguageQuality, LanguageSupport,
    OpenAIAdapter,
};
use crate::error::Error;

pub const ILMU_ASR_MODEL: &str = "ilmu-asr-v4.2";

const SUPPORTED_LANGUAGES: &[&str] = &["en", "ms", "zh"];

#[derive(Clone)]
pub struct IlmuAdapter {
    live: OpenAIAdapter,
}

impl Default for IlmuAdapter {
    fn default() -> Self {
        Self {
            live: OpenAIAdapter::default().with_live_provider("ilmu"),
        }
    }
}

impl IlmuAdapter {
    pub const API_BASE: &'static str = "https://api.ilmu.ai/v1";
    pub const HOST: &'static str = "api.ilmu.ai";

    pub fn is_host(host: &str) -> bool {
        host == "ilmu.ai" || host.ends_with(".ilmu.ai")
    }

    pub fn models() -> &'static [&'static str] {
        &[ILMU_ASR_MODEL]
    }

    pub fn language_support(languages: &[anlg_language::Language]) -> LanguageSupport {
        LanguageSupport::min(languages.iter().map(|language| {
            let code = language.iso639().code();
            let cantonese = code == "zh" && matches!(language.region(), Some("HK" | "MO"));
            if SUPPORTED_LANGUAGES.contains(&code) && !cantonese {
                LanguageSupport::Supported {
                    quality: LanguageQuality::High,
                }
            } else {
                LanguageSupport::NotSupported
            }
        }))
    }

    pub fn language_support_live(languages: &[anlg_language::Language]) -> LanguageSupport {
        Self::language_support(languages)
    }

    pub fn language_support_batch(languages: &[anlg_language::Language]) -> LanguageSupport {
        Self::language_support(languages)
    }

    pub(crate) fn resolve_model(model: Option<&str>) -> &str {
        match model.map(str::trim) {
            Some(model) if !model.is_empty() && !crate::providers::is_meta_model(model) => model,
            _ => ILMU_ASR_MODEL,
        }
    }

    pub(crate) fn language_hint(params: &ListenParams) -> Option<String> {
        match params.languages.as_slice() {
            [language] => Some(language.iso639().code().to_string()),
            _ => None,
        }
    }

    pub(crate) fn untagged_base(api_base: &str) -> String {
        let Ok(mut url) = url::Url::parse(api_base) else {
            return api_base.to_string();
        };
        if !url.query_pairs().any(|(key, _)| key == "provider") {
            return api_base.to_string();
        }
        let query: Vec<_> = url
            .query_pairs()
            .filter(|(key, _)| key != "provider")
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        url.set_query(None);
        if !query.is_empty() {
            url.query_pairs_mut().extend_pairs(query);
        }
        url.to_string()
    }

    fn single_language_params(params: &ListenParams) -> ListenParams {
        let mut params = params.clone();
        if params.languages.len() > 1 {
            params.languages.clear();
        }
        params
    }
}

impl BatchSttAdapter for IlmuAdapter {
    fn provider_name(&self) -> &'static str {
        "ilmu"
    }

    fn is_supported_languages(
        &self,
        languages: &[anlg_language::Language],
        _model: Option<&str>,
    ) -> bool {
        Self::language_support_batch(languages).is_supported()
    }

    fn transcribe_file<'a, P: AsRef<Path> + Send + 'a>(
        &'a self,
        client: &'a ClientWithMiddleware,
        api_base: &'a str,
        api_key: &'a str,
        params: &'a ListenParams,
        file_path: P,
    ) -> BatchFuture<'a> {
        let path = file_path.as_ref().to_path_buf();
        Box::pin(async move {
            if api_key.trim().is_empty() {
                return Err(Error::provider_configuration(
                    "ilmu",
                    "ILMU requires an API key from console.ilmu.ai.",
                ));
            }
            let params = Self::single_language_params(params);
            let api_base = Self::untagged_base(api_base);
            transcribe(
                client,
                &api_base,
                api_key,
                &params,
                &path,
                OpenAICompatibleBatchConfig {
                    provider: "ilmu",
                    default_api_base: Self::API_BASE,
                    default_model: ILMU_ASR_MODEL,
                    transcription_path: "audio/transcriptions",
                    response_format: Some("verbose_json"),
                    timestamp_field: None,
                    include_language: true,
                    include_prompt: true,
                },
            )
            .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn language(code: &str) -> anlg_language::Language {
        code.parse::<anlg_language::ISO639>().unwrap().into()
    }

    #[test]
    fn supports_only_malaysian_languages() {
        assert!(IlmuAdapter::language_support(&[language("ms"), language("en")]).is_supported());
        assert!(IlmuAdapter::language_support(&[language("zh")]).is_supported());
        assert!(!IlmuAdapter::language_support(&[language("ms"), language("ja")]).is_supported());
    }

    #[test]
    fn cantonese_is_not_offered_as_supported_chinese() {
        let cantonese = anlg_language::Language::with_region(anlg_language::ISO639::Zh, "HK");
        assert!(!IlmuAdapter::language_support(&[cantonese]).is_supported());
    }

    #[tokio::test]
    async fn batch_sends_model_language_and_terms_and_spreads_the_single_segment() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .and(header("authorization", "Bearer test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "Selamat pagi semua, let's start.",
                "language": "ms",
                "duration": 4.0,
                "segments": [{"id": 0, "start": 0.0, "end": 4.0, "text": "Selamat pagi semua, let's start."}]
            })))
            .mount(&server)
            .await;
        let params = ListenParams {
            languages: vec![language("ms")],
            keywords: vec!["Anarlog".to_string(), "MUI".to_string()],
            ..Default::default()
        };

        let response = IlmuAdapter::default()
            .transcribe_file(
                &crate::http_client::create_client(),
                &server.uri(),
                "test-key",
                &params,
                anlg_data::english_1::AUDIO_PATH,
            )
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let body = String::from_utf8_lossy(&requests[0].body);
        assert!(body.contains("name=\"model\"\r\n\r\nilmu-asr-v4.2\r\n"));
        assert!(body.contains("name=\"language\"\r\n\r\nms\r\n"));
        assert!(body.contains("name=\"response_format\"\r\n\r\nverbose_json\r\n"));
        assert!(body.contains("name=\"prompt\"\r\n\r\nAnarlog, MUI\r\n"));
        assert!(!body.contains("timestamp_granularities"));

        let alternative = &response.results.channels[0].alternatives[0];
        assert_eq!(alternative.transcript, "Selamat pagi semua, let's start.");
        assert_eq!(alternative.words.len(), 5);
        assert!(alternative.words[0].end <= alternative.words[1].start);
        assert!(alternative.words[4].end <= 4.0 + f64::EPSILON);
        assert_eq!(
            response.metadata["timing_source"],
            "provider_segment_interpolated"
        );
    }

    #[tokio::test]
    async fn code_switched_sessions_send_no_language_hint() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "text": "ok" })),
            )
            .mount(&server)
            .await;
        let params = ListenParams {
            languages: vec![language("ms"), language("en")],
            ..Default::default()
        };

        IlmuAdapter::default()
            .transcribe_file(
                &crate::http_client::create_client(),
                &server.uri(),
                "test-key",
                &params,
                anlg_data::english_1::AUDIO_PATH,
            )
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let body = String::from_utf8_lossy(&requests[0].body);
        assert!(!body.contains("name=\"language\""));
    }

    #[tokio::test]
    async fn missing_key_fails_before_upload() {
        let error = IlmuAdapter::default()
            .transcribe_file(
                &crate::http_client::create_client(),
                IlmuAdapter::API_BASE,
                "  ",
                &ListenParams::default(),
                anlg_data::english_1::AUDIO_PATH,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::ProviderConfiguration { .. }));
    }
}
