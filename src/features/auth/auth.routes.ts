import { Router } from 'express';
import { AuthController } from './auth.controller';
import { authenticate } from '../../core/middlewares/auth.middleware';
import { validateRequest } from '../../utils/validators/validate-request';
import { changePasswordSchema, forgotPasswordSchema, googleSignInSchema, loginSchema, logoutSchema, refreshTokenSchema, registerSchema, resetPasswordSchema, sendVerificationEmailSchema, verifyEmailSchema } from '../../utils/validators/auth.validator';


const router = Router();


// Public routes
router.post('/register', validateRequest(registerSchema), AuthController.register);
router.post('/login', validateRequest(loginSchema), AuthController.login);
router.post('/refresh-token', validateRequest(refreshTokenSchema), AuthController.refreshToken);
router.post('/verify-email', validateRequest(verifyEmailSchema), AuthController.verifyEmail);
router.post('/forgot-password', validateRequest(forgotPasswordSchema), AuthController.forgotPassword);
router.post('/reset-password', validateRequest(resetPasswordSchema), AuthController.resetPassword);
router.post('/send-verification-email', validateRequest(sendVerificationEmailSchema), AuthController.sendVerificationEmail);
// Google OAuth routes
router.get('/google-signin', validateRequest(googleSignInSchema), AuthController.googleSignIn);
// [TODO]: ADD SAML SCHOOL AUTHENTICATION PROVIDER 

// Protected routes
router.post('/change-password', authenticate, validateRequest(changePasswordSchema), AuthController.changePassword);
router.post('/logout', authenticate, validateRequest(logoutSchema), AuthController.logout);

export default router; 