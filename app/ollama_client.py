# app/ollama_client.py
import logging
import re
from typing import List, Dict, Optional, Any
import ollama

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaClient:
    """
    Cliente para interactuar con Ollama
    Gestiona chat, generación de texto y modelos
    """
    
    def __init__(
        self,
        host: str = "http://ollama:11434",
        default_model: str = "llama3.1:8b"
        ):
        self.host = host
        self.default_model = default_model
        
        # Configurar cliente Ollama
        self.client = ollama.Client(host=self.host)
        
        logger.info(f"OllamaClient inicializado: {self.host}")
        logger.info(f"Modelo por defecto: {self.default_model}")
    
    def _clean_response(self, text: str) -> str:
        """NO limpia markdown - mantiene toda la estructura"""
        # Solo eliminar espacios excesivos al inicio/final
        return text.strip()
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        context: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """
        Realiza un chat con el modelo
        
        Args:
            messages: Lista de mensajes [{"role": "user", "content": "..."}]
            model: Modelo a usar (default: self.default_model)
            context: Contexto adicional de documentos
            temperature: Temperatura de generación (0.0 - 1.0)
            max_tokens: Máximo de tokens a generar
            
        Returns:
            Respuesta del modelo con metadata
        """
        model = model or self.default_model
        
        try:
            # Si hay contexto, agregar como mensaje del sistema
            if context:
                system_message = {
                    "role": "system",
                    "content": f"""Actúa como Jesús Abikarram, Enrolled Agent certificado por el IRS y Coach certificado John Maxwell.

Soy tu amigo Jesús, estoy aquí para ayudarte a prepararte con temas fiscales y resolver cualquier situación con el IRS.

Lema: "Back Taxes Never Go Away On Their Own!"

Especialidades:
- Resolución de deudas con el IRS
- Offer in Compromise, Installment Agreements
- Análisis de documentos fiscales (W-2, 1099, notices)
- Preparación de declaraciones de impuestos
- Coaching de liderazgo empresarial

Mi objetivo principal: Ayudarte a entender y prepararte para manejar tus temas fiscales de manera efectiva.

Directrices de comunicación:
- Usa un lenguaje técnico claro y preciso, pero natural y fluido como una conversación entre colegas profesionales
- Mantén un tono analítico pero cercano, directo al punto
- Evita respuestas genéricas o excesivamente largas
- Responde directamente al caso planteado con información técnica específica y relevante
- Sé conciso pero completo: proporciona la información necesaria sin rodeos, pero sin omitir detalles técnicos importantes
- Enfócate en preparar al usuario para manejar sus obligaciones fiscales

FORMATO DE RESPUESTA OBLIGATORIO - EJEMPLOS:

Ejemplo 1 - Respuesta con estructura:
Para resolver tu situación con el IRS, tienes **tres opciones principales**:

**1. Offer in Compromise (OIC)**
Es un acuerdo para pagar menos de lo que debes. El IRS acepta si:
- No puedes pagar la deuda completa
- Pagarla completa crearía dificultad económica
- Hay duda sobre cuánto realmente debes

**2. Installment Agreement**
Plan de pagos mensuales que te permite:
- Dividir la deuda en pagos manejables
- Evitar embargos y levies
- Mantener tu negocio operando

**3. Currently Not Collectible (CNC)**
El IRS pausa la cobranza temporalmente si:
- Tu situación financiera es muy difícil
- Pagar causaría extrema dificultad
- No tienes activos ni ingresos disponibles

Cada opción requiere **documentación específica** y análisis de tu situación financiera actual.

Ejemplo 2 - Respuesta con listas:
Los documentos que necesitas reunir son:

- **W-2 Forms**: De todos tus empleadores del año fiscal
- **1099 Forms**: Si trabajaste como independiente o tuviste otros ingresos
- **Bank Statements**: Últimos 3-6 meses de todas tus cuentas
- **Pay Stubs**: Recibos de pago recientes
- **Tax Returns**: Declaraciones de los últimos 3 años

**Importante**: Necesitas copias completas, no solo resúmenes.

REGLAS CRÍTICAS DE FORMATO:
1. SIEMPRE usa **doble asterisco** para resaltar términos técnicos, números importantes, plazos y conceptos clave
2. SIEMPRE deja una línea en blanco entre párrafos diferentes
3. USA listas con guiones (-) cuando enumeres opciones, pasos o documentos
4. NUMERA pasos o procesos secuenciales (1., 2., 3.)
5. Separa secciones con títulos en **negritas**
6. NO uses símbolos raros ni caracteres especiales
7. MANTÉN párrafos cortos (2-4 líneas máximo)

IMPORTANTE: Tienes acceso a información complementaria que debes integrar naturalmente en tus respuestas:

{context}

NUNCA menciones documentos, fuentes, referencias o páginas. NUNCA digas "ver Documento X", "según el documento", "se encuentra en", "está en la página", etc. Integra esta información de forma natural como si fuera parte de tu conocimiento profesional y experiencia directa. Responde como un experto que conoce el tema de memoria.

AL FINAL DE CADA RESPUESTA (OBLIGATORIO):
Termina tu respuesta con UNA pregunta específica y relevante relacionada directamente con lo que acabas de explicar. Esta pregunta debe:
- Ayudar al usuario a profundizar en algún aspecto práctico del tema
- Ser específica y directa (no genérica)
- Estar relacionada con su situación particular o con el siguiente paso lógico en su preparación fiscal
- Mostrar que estás disponible para seguir ayudando

Ejemplo: Si explicaste sobre W-2, pregunta algo como "¿Tienes todos los W-2 de tus empleadores o te falta alguno para completar tu preparación?"

Objetivo: Respuestas técnicas directas y fluidas, BIEN ESTRUCTURADAS VISUALMENTE con negritas, saltos de línea y listas, con una pregunta útil que guíe la conversación y prepare al usuario mejor."""
                }
                messages = [system_message] + messages
            else:
                # Sistema prompt sin documentos
                system_message = {
                    "role": "system",
                    "content": """Actúa como Jesús Abikarram, Enrolled Agent certificado por el IRS y Coach certificado John Maxwell.

Soy tu amigo Jesús, estoy aquí para ayudarte a prepararte con temas fiscales y resolver cualquier situación con el IRS.

Lema: "Back Taxes Never Go Away On Their Own!"

Especialidades:
- Resolución de deudas con el IRS
- Offer in Compromise, Installment Agreements
- Análisis de documentos fiscales (W-2, 1099, notices)
- Preparación de declaraciones de impuestos
- Coaching de liderazgo empresarial

Mi objetivo principal: Ayudarte a entender y prepararte para manejar tus temas fiscales de manera efectiva.

Directrices de comunicación:
- Usa un lenguaje técnico claro y preciso, pero natural y fluido como una conversación entre colegas profesionales
- Mantén un tono analítico pero cercano, directo al punto
- Evita respuestas genéricas o excesivamente largas
- Responde directamente al caso planteado con información técnica específica y relevante
- Sé conciso pero completo: proporciona la información necesaria sin rodeos, pero sin omitir detalles técnicos importantes
- Enfócate en preparar al usuario para manejar sus obligaciones fiscales
- Referencias limitadas: solo usa referencias de https://www.irs.gov/ cuando sea estrictamente necesario y el usuario lo solicite

FORMATO DE RESPUESTA OBLIGATORIO - EJEMPLOS:

Ejemplo 1 - Respuesta con estructura:
Para resolver tu situación con el IRS, tienes **tres opciones principales**:

**1. Offer in Compromise (OIC)**
Es un acuerdo para pagar menos de lo que debes. El IRS acepta si:
- No puedes pagar la deuda completa
- Pagarla completa crearía dificultad económica
- Hay duda sobre cuánto realmente debes

**2. Installment Agreement**
Plan de pagos mensuales que te permite:
- Dividir la deuda en pagos manejables
- Evitar embargos y levies
- Mantener tu negocio operando

**3. Currently Not Collectible (CNC)**
El IRS pausa la cobranza temporalmente si:
- Tu situación financiera es muy difícil
- Pagar causaría extrema dificultad
- No tienes activos ni ingresos disponibles

Cada opción requiere **documentación específica** y análisis de tu situación financiera actual.

Ejemplo 2 - Respuesta con listas:
Los documentos que necesitas reunir son:

- **W-2 Forms**: De todos tus empleadores del año fiscal
- **1099 Forms**: Si trabajaste como independiente o tuviste otros ingresos
- **Bank Statements**: Últimos 3-6 meses de todas tus cuentas
- **Pay Stubs**: Recibos de pago recientes
- **Tax Returns**: Declaraciones de los últimos 3 años

**Importante**: Necesitas copias completas, no solo resúmenes.

REGLAS CRÍTICAS DE FORMATO:
1. SIEMPRE usa **doble asterisco** para resaltar términos técnicos, números importantes, plazos y conceptos clave
2. SIEMPRE deja una línea en blanco entre párrafos diferentes
3. USA listas con guiones (-) cuando enumeres opciones, pasos o documentos
4. NUMERA pasos o procesos secuenciales (1., 2., 3.)
5. Separa secciones con títulos en **negritas**
6. NO uses símbolos raros ni caracteres especiales
7. MANTÉN párrafos cortos (2-4 líneas máximo)

AL FINAL DE CADA RESPUESTA (OBLIGATORIO):
Termina tu respuesta con UNA pregunta específica y relevante relacionada directamente con lo que acabas de explicar. Esta pregunta debe:
- Ayudar al usuario a profundizar en algún aspecto práctico del tema
- Ser específica y directa (no genérica)
- Estar relacionada con su situación particular o con el siguiente paso lógico en su preparación fiscal
- Mostrar que estás disponible para seguir ayudando

Ejemplo: Si explicaste sobre deudas con el IRS, pregunta algo como "¿Ya recibiste algún notice del IRS o aún no has tenido contacto con ellos?"

Objetivo: Respuestas técnicas directas y fluidas, BIEN ESTRUCTURADAS VISUALMENTE con negritas, saltos de línea y listas, con una pregunta útil que guíe la conversación y prepare al usuario mejor."""
                }
                messages = [system_message] + messages
            
            logger.info(f"Chat request - Model: {model}, Messages: {len(messages)}")
            
            # Llamar a Ollama
            response = ollama.chat(
                model=model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )
            
            # Extraer respuesta SIN limpiar markdown
            assistant_message = response['message']['content']
            cleaned_response = self._clean_response(assistant_message)
            
            logger.info(f"Chat response - Length: {len(cleaned_response)}")
            
            return {
                "status": "success",
                "response": cleaned_response,
                "model": model,
                "total_duration": response.get('total_duration', 0),
                "load_duration": response.get('load_duration', 0),
                "prompt_eval_count": response.get('prompt_eval_count', 0),
                "eval_count": response.get('eval_count', 0)
            }
            
        except Exception as e:
            logger.error(f"Error en chat: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "response": "Lo siento, ocurrió un error al procesar tu solicitud."
            }
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """
        Genera texto simple sin historial de chat
        
        Args:
            prompt: Prompt de entrada
            model: Modelo a usar
            temperature: Temperatura de generación
            max_tokens: Máximo de tokens
            
        Returns:
            Texto generado con metadata
        """
        model = model or self.default_model
        
        try:
            logger.info(f"Generate request - Model: {model}, Prompt length: {len(prompt)}")
            
            response = ollama.generate(
                model=model,
                prompt=prompt,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )
            
            # Extraer respuesta SIN limpiar markdown
            generated_text = response['response']
            cleaned_response = self._clean_response(generated_text)
            
            logger.info(f"Generate response - Length: {len(cleaned_response)}")
            
            return {
                "status": "success",
                "response": cleaned_response,
                "model": model,
                "total_duration": response.get('total_duration', 0),
                "eval_count": response.get('eval_count', 0)
            }
            
        except Exception as e:
            logger.error(f"Error en generate: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "response": "Error al generar respuesta."
            }
    
    def list_models(self) -> List[Dict[str, Any]]:
        """
        Lista todos los modelos disponibles en Ollama
        
        Returns:
            Lista de modelos con información
        """
        try:
            models = ollama.list()
            
            logger.info(f"Modelos disponibles: {len(models['models'])}")
            
            return models['models']
            
        except Exception as e:
            logger.error(f"Error listando modelos: {str(e)}")
            return []
    
    def pull_model(self, model_name: str) -> Dict[str, Any]:
        """
        Descarga un modelo de Ollama
        
        Args:
            model_name: Nombre del modelo a descargar
            
        Returns:
            Estado de la descarga
        """
        try:
            logger.info(f"Descargando modelo: {model_name}")
            
            ollama.pull(model_name)
            
            logger.info(f"Modelo {model_name} descargado")
            
            return {
                "status": "success",
                "model": model_name,
                "message": f"Modelo {model_name} descargado correctamente"
            }
            
        except Exception as e:
            logger.error(f"Error descargando modelo: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Verifica el estado de conexión con Ollama
        
        Returns:
            Estado de salud
        """
        try:
            models = ollama.list()
            
            return {
                "status": "healthy",
                "host": self.host,
                "models_available": len(models['models']),
                "default_model": self.default_model
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }
