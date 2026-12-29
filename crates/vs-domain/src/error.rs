use thiserror::Error;

#[derive(Debug, Error)]
pub enum DomainError {
    #[error("Nicho desconocido: {0}")]
    UnknownNiche(String),
    #[error("Engine desconocido: {0}")]
    UnknownEngine(String),
    #[error("El guion está vacío o no tiene texto hablable")]
    EmptyScript,
    #[error("Validación fallida: {0}")]
    Validation(String),
    #[error("Error WAV: {0}")]
    Wav(String),
    #[error("Error de I/O: {0}")]
    Io(String),
    #[error("Error de adaptador: {0}")]
    Adapter(String),
}
