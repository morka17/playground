import { AuthProvider, Role } from '@prisma/client';

export interface RegisterDTO {
  email: string;
  password: string;
  phone?: string;
  role: Role;
  authProvider?: AuthProvider;
}

export interface LoginDTO {
  email: string;
  password: string;
}

export interface ResetPasswordDTO {
  email: string;
  token: string;
  newPassword: string;
}

export interface ChangePasswordDTO {
  oldPassword: string;
  newPassword: string;
}

export interface ForgotPasswordDTO {
  email: string;
}

export interface VerifyEmailDTO {
  email: string;
  token: string;
}

export interface RefreshTokenDTO {
  refreshToken: string;
}

export interface AuthResponse {
  user: {
    id: string;
    email: string;
    role: Role;
  };
  tokens: {
    accessToken: string;
    refreshToken: string;
  };
} 

export interface BaseResponse<T> {
  success: boolean;
  message: string;
  code?: number;
  data?: T;
  errors?: {
    field?: string;
    code?: string;
    message: string;
  }[];
  timestamp: string;
}

export interface GoogleSignInDTO {
  idToken: string;
  accessToken?: string;
}

export interface SendVerificationEmailDTO {
  email: string;
  verificationType: 'email' | 'phone' | 'RESET_PASSWORD';
}



export interface AuthResponseInterface {
  success: boolean;
  code?: number;
  message: string;
  data?: AuthResponse;
  errors?: {
    field?: string;
    code?: string;
    message: string;
  }[];
  timestamp: string;
}


