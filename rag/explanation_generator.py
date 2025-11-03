"""
RAG Pipeline: Sinh giải thích tự nhiên cho recommendations
Sử dụng Retrieval-Augmented Generation để tạo explanations có context
"""
import torch
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM


class ExplanationGenerator:
    """
    Generator sử dụng LLM để sinh giải thích cho recommendations
    Kết hợp với retrieved context từ metadata
    """
    
    def __init__(
        self, 
        model_name: str = 'gpt2', 
        device: str = 'cpu',
        use_rag: bool = True
    ):
        """
        Args:
            model_name: Tên LLM model từ HuggingFace
            device: 'cpu' hoặc 'cuda'
            use_rag: Có sử dụng RAG hay không
        """
        self.device = device
        self.use_rag = use_rag
        
        # Load tokenizer và model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        
        # RAG context storage
        self.item_contexts: Dict[int, str] = {}
        self.user_profiles: Dict[int, str] = {}
    
    def add_item_context(self, item_id: int, context: str, item_type: str = 'movie'):
        """
        Thêm context cho một item
        
        Args:
            item_id: ID của item
            context: Context string (description, reviews, etc.)
            item_type: 'book' hoặc 'movie'
        """
        key = f"{item_type}_{item_id}"
        self.item_contexts[key] = context
    
    def add_user_profile(self, user_id: int, profile: str):
        """
        Thêm user profile cho RAG context
        
        Args:
            user_id: ID của user
            profile: User profile string (interests, history, etc.)
        """
        self.user_profiles[user_id] = profile
    
    def retrieve_context(self, item_id: int, item_type: str, top_k: int = 3) -> str:
        """
        Retrieve context cho một item (RAG retrieval step)
        
        Args:
            item_id: ID của item
            item_type: 'book' hoặc 'movie'
            top_k: Số lượng context snippets
            
        Returns:
            Retrieved context string
        """
        key = f"{item_type}_{item_id}"
        
        if key in self.item_contexts:
            # Return full context hoặc extract top_k paragraphs
            context = self.item_contexts[key]
            
            # Simple extraction: lấy first top_k sentences
            sentences = context.split('.')
            if len(sentences) > top_k:
                context = '. '.join(sentences[:top_k])
            
            return context
        
        return f"This is a {item_type} with ID {item_id}"
    
    def generate_explanation(
        self,
        user_id: int,
        item_id: int,
        rating_score: float,
        item_type: str = 'movie',
        reason: Optional[str] = None
    ) -> str:
        """
        Sinh giải thích cho một recommendation
        
        Args:
            user_id: ID của user
            item_id: ID của item được recommend
            rating_score: Predicted rating score
            item_type: 'book' hoặc 'movie'
            reason: Lý do recommend (optional)
            
        Returns:
            Explanation string
        """
        # Retrieve context
        if self.use_rag:
            context = self.retrieve_context(item_id, item_type)
        else:
            context = f"This {item_type} might interest you"
        
        # Build prompt
        user_context = self.user_profiles.get(user_id, "a user")
        
        # Template
        template = f"""Based on your preferences and viewing history, I recommend this {item_type} (score: {rating_score:.2f}) because: {context}"""
        
        if reason:
            template += f" Additionally, {reason}"
        
        # Nếu sử dụng model để generate thêm
        if self.model:
            try:
                # Simple generation
                inputs = self.tokenizer(template, return_tensors='pt', truncation=True, max_length=512)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract explanation part
                if 'because:' in generated_text:
                    explanation = generated_text.split('because:')[-1].strip()
                    return explanation
            except Exception as e:
                print(f"Generation error: {e}")
        
        # Fallback: return template
        return template
    
    def generate_batch_explanations(
        self,
        user_id: int,
        recommendations: List[Tuple[int, float, str]],
        include_metadata: bool = True
    ) -> List[str]:
        """
        Sinh explanations cho một batch recommendations
        
        Args:
            user_id: ID của user
            recommendations: List [(item_id, score, item_type), ...]
            include_metadata: Có include metadata không
            
        Returns:
            List explanations
        """
        explanations = []
        
        for item_id, score, item_type in recommendations:
            explanation = self.generate_explanation(
                user_id, item_id, score, item_type
            )
            explanations.append(explanation)
        
        return explanations
    
    def explain_hybrid_recommendation(
        self,
        user_id: int,
        item_id: int,
        cf_score: float,
        semantic_score: float,
        item_type: str = 'movie'
    ) -> str:
        """
        Giải thích cho hybrid recommendation (kết hợp CF + semantic)
        
        Args:
            user_id: User ID
            item_id: Item ID
            cf_score: Collaborative filtering score
            semantic_score: Semantic similarity score
            item_type: 'book' hoặc 'movie'
            
        Returns:
            Explanation
        """
        # Determine main reason
        if semantic_score > 0.7:
            reason = "this item closely matches your interests based on similar themes and topics"
        elif cf_score > 4.0:
            reason = "users similar to you have highly rated this item"
        else:
            reason = "this item aligns with your preferences"
        
        # Retrieve context
        context = ""
        if self.use_rag:
            context = self.retrieve_context(item_id, item_type)
        
        # Build explanation
        explanation = f"""
Based on collaborative filtering (score: {cf_score:.2f}) and semantic analysis (score: {semantic_score:.2f}), 
I recommend this {item_type} because {reason}. 
{context}
"""
        
        return explanation.strip()


class SimpleExplanationGenerator:
    """
    Simple generator không sử dụng LLM, chỉ dựa vào templates
    Nhanh hơn và không cần GPU
    """
    
    def __init__(self):
        self.item_contexts: Dict[int, str] = {}
    
    def add_item_context(self, item_id: int, context: str):
        self.item_contexts[item_id] = context
    
    def generate_explanation(
        self,
        user_id: int,
        item_id: int,
        score: float,
        similarity_reason: str = None,
        cf_reason: str = None
    ) -> str:
        """Generate simple explanation"""
        context = self.item_contexts.get(item_id, "")
        
        explanation = f"I recommend this item (score: {score:.2f})"
        
        if similarity_reason:
            explanation += f" because it matches your interests: {similarity_reason}"
        elif cf_reason:
            explanation += f" because {cf_reason}"
        
        if context:
            explanation += f"\n\nAbout this item: {context[:200]}..."
        
        return explanation

