use anlg_ws_client::client::Message;
use openai_transcription::realtime::{
    AudioConfig, AudioFormat, AudioFormatType, AudioInputConfig, ClientEvent, SessionConfig,
    SessionType, TranscriptionConfig, TurnDetectionConfig, TurnDetectionType,
};
use owhisper_interface::ListenParams;
use owhisper_interface::stream::StreamResponse;

use super::IlmuAdapter;
use crate::adapter::RealtimeSttAdapter;

const LIVE_SAMPLE_RATE: u32 = 24_000;
const VAD_THRESHOLD: f32 = 0.5;
const VAD_PREFIX_PADDING_MS: u32 = 300;
const VAD_SILENCE_DURATION_MS: u32 = 500;
const MAX_PROMPT_CHARS: usize = 2_000;

impl IlmuAdapter {
    pub(crate) fn build_ws_url_from_base(api_base: &str, model: &str) -> url::Url {
        let mut url = match url::Url::parse(api_base) {
            Ok(parsed) if parsed.host_str().is_some() => {
                let mut url = parsed.clone();
                url.set_query(None);
                crate::adapter::set_scheme_from_host(&mut url);
                crate::adapter::append_path_if_missing(&mut url, "realtime");
                for (key, value) in crate::adapter::extract_query_params(&parsed)
                    .into_iter()
                    .filter(|(key, _)| key != "model" && key != "provider")
                {
                    url.query_pairs_mut().append_pair(&key, &value);
                }
                url
            }
            _ => format!("wss://{}/v1/realtime", Self::HOST)
                .parse()
                .expect("invalid_default_ilmu_ws_url"),
        };
        url.query_pairs_mut().append_pair("model", model);
        url
    }

    pub(crate) fn prompt_from_keywords(keywords: &[String]) -> Option<String> {
        let mut prompt = String::new();
        for term in keywords.iter().map(|k| k.trim()).filter(|k| !k.is_empty()) {
            let separator = if prompt.is_empty() { "" } else { ", " };
            if prompt.chars().count() + separator.len() + term.chars().count() > MAX_PROMPT_CHARS {
                break;
            }
            prompt.push_str(separator);
            prompt.push_str(term);
        }
        (!prompt.is_empty()).then_some(prompt)
    }

    fn session_update(params: &ListenParams) -> ClientEvent {
        ClientEvent::SessionUpdate {
            event_id: None,
            session: SessionConfig {
                session_type: SessionType::Transcription,
                audio: Some(AudioConfig {
                    input: Some(AudioInputConfig {
                        format: Some(AudioFormat {
                            format_type: AudioFormatType::AudioPcm,
                            rate: Some(LIVE_SAMPLE_RATE),
                        }),
                        transcription: Some(TranscriptionConfig {
                            model: Self::resolve_model(params.model.as_deref()).to_string(),
                            language: Self::language_hint(params),
                            languages: None,
                            keywords: None,
                            prompt: Self::prompt_from_keywords(&params.keywords),
                        }),
                        turn_detection: Some(TurnDetectionConfig {
                            detection_type: TurnDetectionType::ServerVad,
                            create_response: None,
                            interrupt_response: None,
                            idle_timeout_ms: None,
                            eagerness: None,
                            threshold: Some(VAD_THRESHOLD),
                            prefix_padding_ms: Some(VAD_PREFIX_PADDING_MS),
                            silence_duration_ms: Some(VAD_SILENCE_DURATION_MS),
                        }),
                        noise_reduction: None,
                    }),
                }),
                include: None,
            },
        }
    }
}

impl RealtimeSttAdapter for IlmuAdapter {
    fn fork_session(&self) -> Self {
        Self {
            live: self.live.fork_session(),
        }
    }

    fn provider_name(&self) -> &'static str {
        "ilmu"
    }

    fn is_supported_languages(
        &self,
        languages: &[anlg_language::Language],
        _model: Option<&str>,
    ) -> bool {
        Self::language_support_live(languages).is_supported()
    }

    fn supports_native_multichannel(&self) -> bool {
        false
    }

    fn build_ws_url(&self, api_base: &str, params: &ListenParams, _channels: u8) -> url::Url {
        Self::build_ws_url_from_base(api_base, Self::resolve_model(params.model.as_deref()))
    }

    fn build_auth_header(&self, api_key: Option<&str>) -> Option<(&'static str, String)> {
        let key = api_key?.trim();
        (!key.is_empty()).then(|| ("Authorization", format!("Bearer {key}")))
    }

    fn keep_alive_message(&self) -> Option<Message> {
        None
    }

    fn finalize_message(&self) -> Message {
        self.live.finalize_message()
    }

    fn audio_to_message(&self, audio: bytes::Bytes) -> Message {
        self.live.audio_to_message(audio)
    }

    fn initial_message(
        &self,
        api_key: Option<&str>,
        params: &ListenParams,
        channels: u8,
    ) -> Option<Message> {
        let _ = self.live.initial_message(api_key, params, channels);
        let json = serde_json::to_string(&Self::session_update(params)).ok()?;
        Some(Message::Text(json.into()))
    }

    fn parse_response(&self, raw: &str) -> Vec<StreamResponse> {
        self.live.parse_response(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn language(code: &str) -> anlg_language::Language {
        code.parse::<anlg_language::ISO639>().unwrap().into()
    }

    fn session_json(params: &ListenParams) -> serde_json::Value {
        let Some(Message::Text(text)) =
            IlmuAdapter::default().initial_message(Some("k"), params, 1)
        else {
            panic!("expected text session.update");
        };
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn ws_url_targets_ilmu_realtime_with_model_query() {
        for (base, expected) in [
            ("", "wss://api.ilmu.ai/v1/realtime?model=ilmu-asr-v4.2"),
            (
                "https://api.ilmu.ai/v1",
                "wss://api.ilmu.ai/v1/realtime?model=ilmu-asr-v4.2",
            ),
            (
                "https://api.ilmu.ai/v1/?model=old",
                "wss://api.ilmu.ai/v1/realtime?model=ilmu-asr-v4.2",
            ),
            (
                "http://localhost:9000/v1",
                "ws://localhost:9000/v1/realtime?model=ilmu-asr-v4.2",
            ),
            (
                "https://stt.example.my/v1?provider=ilmu",
                "wss://stt.example.my/v1/realtime?model=ilmu-asr-v4.2",
            ),
        ] {
            let url = IlmuAdapter::default().build_ws_url(base, &ListenParams::default(), 1);
            assert_eq!(url.as_str(), expected, "base: {base}");
        }
    }

    #[test]
    fn session_declares_24khz_pcm_server_vad_and_ilmu_model_without_openai_extras() {
        let json = session_json(&ListenParams {
            languages: vec![language("ms")],
            keywords: vec!["YTL".into(), "Bursa".into()],
            sample_rate: 16_000,
            ..Default::default()
        });
        assert_eq!(json["type"], "session.update");
        let input = &json["session"]["audio"]["input"];
        assert_eq!(input["format"]["rate"], 24_000);
        assert_eq!(input["transcription"]["model"], "ilmu-asr-v4.2");
        assert_eq!(input["transcription"]["language"], "ms");
        assert_eq!(input["transcription"]["prompt"], "YTL, Bursa");
        assert_eq!(input["turn_detection"]["type"], "server_vad");
        assert!(json["session"].get("include").is_none());
        assert!(input["transcription"].get("keywords").is_none());
    }

    #[test]
    fn code_switched_sessions_omit_the_language_hint() {
        let json = session_json(&ListenParams {
            languages: vec![language("ms"), language("en"), language("zh")],
            ..Default::default()
        });
        assert!(
            json["session"]["audio"]["input"]["transcription"]
                .get("language")
                .is_none()
        );
    }

    #[test]
    fn completed_turns_become_final_transcripts() {
        let adapter = IlmuAdapter::default();
        let _ = adapter.initial_message(Some("k"), &ListenParams::default(), 1);
        adapter.parse_response(
            r#"{"type":"input_audio_buffer.speech_started","audio_start_ms":400,"item_id":"item_1","event_id":"e1"}"#,
        );
        adapter.parse_response(
            r#"{"type":"input_audio_buffer.speech_stopped","audio_end_ms":3600,"item_id":"item_1","event_id":"e2"}"#,
        );
        let responses = adapter.parse_response(
            r#"{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","content_index":0,"transcript":"Boleh check bil saya?","usage":{"type":"duration","seconds":3.2},"event_id":"e3"}"#,
        );
        let text = responses
            .iter()
            .filter_map(|response| match response {
                StreamResponse::TranscriptResponse { channel, .. } => {
                    Some(channel.alternatives[0].transcript.clone())
                }
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "Boleh check bil saya?");
    }

    #[test]
    fn realtime_errors_are_attributed_to_ilmu() {
        let responses = IlmuAdapter::default().fork_session().parse_response(
            r#"{"type":"error","event_id":"e1","error":{"type":"invalid_request_error","code":"invalid_api_key","message":"Invalid API key"}}"#,
        );
        assert!(matches!(
            responses.as_slice(),
            [StreamResponse::ErrorResponse { provider, .. }] if provider == "ilmu"
        ));
    }
}
