import torch
import torch.nn as nn
import timm
from transformers import AutoModel

class MBT(nn.Module):
    """Multimodal Bottleneck Transformer (MBT)."""
    def __init__(self, num_classes=3, vision_dim=768, audio_dim=768, bottleneck_dim=256):
        super().__init__()
        self.vision_backbone = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
        
        self.audio_backbone = AutoModel.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593')

        self.bottleneck_tokens = nn.Parameter(torch.randn(1, 1, bottleneck_dim))
        self.vision_to_bottleneck = nn.Linear(vision_dim, bottleneck_dim)
        self.audio_to_bottleneck = nn.Linear(audio_dim, bottleneck_dim)
        
        self.fusion_attention = nn.MultiheadAttention(embed_dim=bottleneck_dim, num_heads=8, batch_first=True)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

    def forward(self, video, audio):
        b, t, c, h, w = video.shape
        video_reshaped = video.view(b * t, c, h, w)
        vision_features = self.vision_backbone.forward_features(video_reshaped)[:, 0]
        vision_features = vision_features.view(b, t, -1).mean(dim=1)

        audio_output = self.audio_backbone(input_values=audio)
        audio_features = audio_output.last_hidden_state.mean(dim=1)
        
        vision_proj = self.vision_to_bottleneck(vision_features).unsqueeze(1)
        audio_proj = self.audio_to_bottleneck(audio_features).unsqueeze(1)
        
        modalities = torch.cat([vision_proj, audio_proj], dim=1)
        bottleneck = self.bottleneck_tokens.expand(b, -1, -1)
        
        fused_features, _ = self.fusion_attention(query=bottleneck, key=modalities, value=modalities)
        
        return self.classifier(fused_features.squeeze(1)) 

# class GlanceFocusTransformer(nn.Module):
#     """
#     A pure transformer version of the GlanceFocus concept.
#     It uses a small, efficient transformer (EfficientFormer-L1) from Hugging Face
#     and a large, powerful transformer (ViT) as the "focus" network.
#     """
#     def __init__(self, num_classes=3):
#         super().__init__()

#         self.glance_net = AutoModel.from_pretrained("snap-research/efficientformer-l1-300")

#         self.focus_net = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0)
   
#         for param in self.glance_net.parameters(): param.requires_grad = False
#         for param in self.focus_net.parameters(): param.requires_grad = False
            

#         glance_feature_dim = 448 # EfficientFormer-L1 feature dimension
#         focus_feature_dim = self.focus_net.num_features # ViT-Base is 768

#         self.gate = nn.Sequential(nn.Linear(glance_feature_dim, 1), nn.Sigmoid())
        
#         self.glance_proj = nn.Linear(glance_feature_dim, focus_feature_dim)

#         self.classifier = nn.Linear(focus_feature_dim, num_classes)

#     def forward(self, x): 
#         b, t, c, h, w = x.shape
#         x_reshaped = x.view(b * t, c, h, w)

#         glance_outputs = self.glance_net(pixel_values=x_reshaped)
#         glance_features_frames = glance_outputs.pooler_output

#         gate_weight_frames = self.gate(glance_features_frames.detach())
 
#         focus_features_frames = self.focus_net.forward_features(x_reshaped)[:, 0]

#         glance_proj_frames = self.glance_proj(glance_features_frames)

#         final_features_frames = (gate_weight_frames * focus_features_frames) + ((1 - gate_weight_frames) * glance_proj_frames)

#         video_features = final_features_frames.view(b, t, -1).mean(dim=1)

#         return self.classifier(video_features)


class GlanceFocusTransformer(nn.Module):
    """
    A pure transformer version of the GlanceFocus concept.
    It uses a small, efficient transformer (EfficientFormer-L1) from Hugging Face
    and a large, powerful transformer (ViT) as the "focus" network.
    """
    def __init__(self, num_classes=3):
        super().__init__()
        
        self.glance_net = AutoModel.from_pretrained("snap-research/efficientformer-l1-300")
        self.focus_net = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0)
            
        glance_feature_dim = 448
        focus_feature_dim = self.focus_net.num_features

        self.gate = nn.Sequential(nn.Linear(glance_feature_dim, 1), nn.Sigmoid())
        self.glance_proj = nn.Linear(glance_feature_dim, focus_feature_dim)
        self.classifier = nn.Linear(focus_feature_dim, num_classes)

    def forward(self, x): 
        b, t, c, h, w = x.shape
        x_reshaped = x.view(b * t, c, h, w)

        glance_outputs = self.glance_net(pixel_values=x_reshaped)
        
        # --- CORRECTED LINE ---
        # Access the sequence of features and take the mean to get a single vector.
        glance_features_frames = glance_outputs.last_hidden_state.mean(dim=1)

        gate_weight_frames = self.gate(glance_features_frames.detach())
        focus_features_frames = self.focus_net.forward_features(x_reshaped)[:, 0]
        glance_proj_frames = self.glance_proj(glance_features_frames)
        final_features_frames = (gate_weight_frames * focus_features_frames) + ((1 - gate_weight_frames) * glance_proj_frames)
        video_features = final_features_frames.view(b, t, -1).mean(dim=1)
        
        return self.classifier(video_features)
    

class GlanceFocusViT(nn.Module):
    """
    Formerly AVGN. A video-only model combining a small glance network (MobileNet)
    and a large focus network (ViT) with a trainable gate.
    """
    def __init__(self, num_classes=3):
        super().__init__()
        self.glance_net = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=0)
        self.focus_net = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0)
            
        glance_feature_dim = 1024 
        focus_feature_dim = self.focus_net.num_features

        self.gate = nn.Sequential(nn.Linear(glance_feature_dim, 1), nn.Sigmoid())
        self.glance_proj = nn.Linear(glance_feature_dim, focus_feature_dim)
        self.classifier = nn.Linear(focus_feature_dim, num_classes)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_reshaped = x.view(b * t, c, h, w)
        
        glance_features_frames = self.glance_net(x_reshaped)
        gate_weight_frames = self.gate(glance_features_frames.detach())
        focus_features_frames = self.focus_net.forward_features(x_reshaped)[:, 0]
        
        glance_proj_frames = self.glance_proj(glance_features_frames)
        
        final_features_frames = (gate_weight_frames * focus_features_frames) + ((1 - gate_weight_frames) * glance_proj_frames)
        
        video_features = final_features_frames.view(b, t, -1).mean(dim=1)
        
        return self.classifier(video_features)

class AudioGlanceViT(nn.Module):
    """
    An implementation of the Audio-Visual Glance Network concept.
    It uses an audio network to create a temporal gate that weighs
    the features of each video frame.
    """
    def __init__(self, num_classes=3, num_frames=16):
        super().__init__()

        self.video_backbone = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0)

        self.audio_backbone = AutoModel.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593')

        vision_dim = self.video_backbone.num_features
        audio_dim = 768 

        self.audio_gate = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, num_frames),
            nn.Sigmoid()
        )

        self.classifier = nn.Linear(vision_dim, num_classes)

    def forward(self, video, audio):

        b, t, c, h, w = video.shape


        audio_features = self.audio_backbone(input_values=audio).last_hidden_state.mean(dim=1)

        gate_weights = self.audio_gate(audio_features)

        video_reshaped = video.view(b * t, c, h, w)

        frame_features = self.video_backbone.forward_features(video_reshaped)[:, 0]

        frame_features = frame_features.view(b, t, -1)

        gated_frame_features = frame_features * gate_weights.unsqueeze(-1)

        final_video_features = gated_frame_features.sum(dim=1)


        return self.classifier(final_video_features)